"""Offline HTTP integration checks. No live models or paid APIs are called."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gateway import make_server


class MockProvider(BaseHTTPRequestHandler):
    received = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.received.append((self.path, self.headers.get('Authorization'), payload))
        if payload['messages'][0]['content'] == 'fail':
            self.send_response(503)
            self.end_headers()
            return
        data = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': 'Mock completion'}}],
                           'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class GatewayIntegrationTest(unittest.TestCase):
    def test_routing_validation_auth_and_failure(self):
        with ThreadingHTTPServer(('127.0.0.1', 0), MockProvider) as upstream:
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            providers = {'primary': {'base_url': f'http://127.0.0.1:{upstream.server_port}/v1',
                                     'api_key_env': 'TEST_PROVIDER_KEY', 'models': ['demo-model']}}
            providers['secondary'] = dict(providers['primary'])
            with patch.dict(os.environ, {'TEST_PROVIDER_KEY': 'test-only-upstream'}):
                with make_server(('127.0.0.1', 0), providers, 'test-only-gateway') as server:
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    url = f'http://127.0.0.1:{server.server_port}'

                    def send(payload, key='test-only-gateway'):
                        req = Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                      headers={'Authorization': 'Bearer ' + key})
                        try:
                            with urlopen(req, timeout=3) as response:
                                return response.status, json.load(response)
                        except HTTPError as error:
                            return error.code, json.load(error)

                    base = {'provider': 'primary', 'model': 'demo-model',
                            'messages': [{'role': 'user', 'content': 'hello'}]}
                    try:
                        with urlopen(url + '/health', timeout=3) as response:
                            self.assertEqual(json.load(response), {'status': 'ok'})
                        status, result = send(base)
                        self.assertEqual(status, 200)
                        self.assertEqual(result['completion']['usage']['completion_tokens'], 2)
                        self.assertEqual(result['gateway']['provider'], 'primary')
                        self.assertGreaterEqual(result['gateway']['latency_ms'], 0)
                        self.assertEqual(MockProvider.received[-1][0], '/v1/chat/completions')
                        self.assertEqual(MockProvider.received[-1][1], 'Bearer test-only-upstream')
                        self.assertNotIn('provider', MockProvider.received[-1][2])
                        self.assertEqual(send(dict(base, provider='secondary'))[1]['gateway']['provider'], 'secondary')
                        self.assertEqual(send(base, key='wrong')[0], 401)
                        for changes in [{'provider': 'unknown'}, {'provider': []}, {'model': 'unknown'},
                                        {'messages': []}, {'max_tokens': True}, {'stream': True}]:
                            self.assertEqual(send(dict(base, **changes))[0], 400)
                        self.assertEqual(send(dict(base, messages=[{'role': 'user', 'content': 'fail'}]))[0], 502)
                        with patch.dict(os.environ, {}, clear=True):
                            self.assertEqual(send(base)[0], 503)
                    finally:
                        server.shutdown()
                        thread.join(timeout=3)
            upstream.shutdown()
            upstream_thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
