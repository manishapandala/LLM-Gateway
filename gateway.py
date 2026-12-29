"""Local prototype routing bounded chat requests to configured compatible providers."""
import argparse
import hmac
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAX_BYTES = 1024 * 1024


class GatewayError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def forward(payload, providers):
    if not isinstance(payload, dict):
        raise GatewayError(400, 'Expected a JSON object')
    provider = payload.get('provider')
    if not isinstance(provider, str) or provider not in providers:
        raise GatewayError(400, 'Unknown provider')
    config = providers[provider]
    model = payload.get('model')
    if not isinstance(model, str) or model not in config.get('models', []):
        raise GatewayError(400, 'Model is not allowed for this provider')
    messages = payload.get('messages')
    if not isinstance(messages, list) or not 1 <= len(messages) <= 100:
        raise GatewayError(400, 'Expected a nonempty bounded message list')
    for message in messages:
        if (not isinstance(message, dict)
                or message.get('role') not in ('system', 'user', 'assistant')
                or not isinstance(message.get('content'), str)
                or not message['content'].strip()):
            raise GatewayError(400, 'Invalid message role or content')
    tokens = payload.get('max_tokens', 256)
    if type(tokens) is not int or not 1 <= tokens <= 8192:
        raise GatewayError(400, 'max_tokens must be an integer between 1 and 8192')
    if payload.get('stream'):
        raise GatewayError(400, 'Streaming is not supported')
    base = config.get('base_url', '').rstrip('/')
    parsed = urlsplit(base)
    local = parsed.hostname in ('localhost', '127.0.0.1', '::1')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise GatewayError(500, 'Invalid provider configuration')
    if not parsed.hostname or not (parsed.scheme == 'https' or (parsed.scheme == 'http' and local)):
        raise GatewayError(500, 'Provider requires HTTPS except on loopback')
    key = os.environ.get(config.get('api_key_env', ''))
    if not key:
        raise GatewayError(503, 'Provider credentials are not configured')
    body = json.dumps({'model': model, 'messages': messages, 'max_tokens': tokens,
                       'stream': False}).encode()
    if len(body) > MAX_BYTES:
        raise GatewayError(413, 'Request is too large')
    request = Request(base + '/chat/completions', data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=15) as response:
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise GatewayError(502, 'Provider response is too large')
        result = json.loads(raw)
        if not isinstance(result, dict) or not isinstance(result.get('choices'), list) or not result['choices']:
            raise GatewayError(502, 'Provider response has no chat choices')
    except HTTPError as error:
        raise GatewayError(502, 'Provider rejected the request') from error
    except (URLError, TimeoutError, OSError) as error:
        raise GatewayError(504, 'Provider connection failed or timed out') from error
    except (ValueError, UnicodeError) as error:
        raise GatewayError(502, 'Provider returned invalid JSON') from error
    metadata = {'provider': provider, 'model': model,
                'latency_ms': round((time.perf_counter() - started) * 1000, 2)}
    return result, metadata


def make_server(address, providers, access_key):
    if not access_key:
        raise ValueError('GATEWAY_API_KEY is required')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # No prompts, provider responses, or credentials in access logs.

        def respond(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond(200 if self.path == '/health' else 404,
                         {'status': 'ok'} if self.path == '/health' else {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.respond(404, {'error': 'Not found'})
                return
            supplied = self.headers.get('Authorization', '').encode()
            if not hmac.compare_digest(supplied, ('Bearer ' + access_key).encode()):
                self.respond(401, {'error': 'Invalid gateway credentials'})
                return
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise GatewayError(400, 'Transfer encoding is not supported')
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                except ValueError as error:
                    raise GatewayError(400, 'Invalid content length') from error
                if length <= 0 or length > MAX_BYTES:
                    raise GatewayError(413, 'Request length is outside the allowed range')
                self.connection.settimeout(15)
                try:
                    payload = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeError) as error:
                    raise GatewayError(400, 'Invalid JSON') from error
                result, metadata = forward(payload, providers)
                self.respond(200, {'completion': result, 'gateway': metadata})
            except GatewayError as error:
                self.respond(error.status, {'error': error.message})
            except (TimeoutError, OSError):
                self.respond(408, {'error': 'Request read timed out'})

    return ThreadingHTTPServer(address, Handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='providers.example.json')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as source:
        providers = json.load(source)
    with make_server(('127.0.0.1', args.port), providers, os.environ.get('GATEWAY_API_KEY')) as server:
        print(f'Local gateway listening on http://127.0.0.1:{server.server_port}')
        server.serve_forever()
