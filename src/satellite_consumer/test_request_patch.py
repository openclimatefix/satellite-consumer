import unittest
from unittest.mock import patch

import requests
from eumdac.request import RequestError

from satellite_consumer.request_patch import construct_patched_request_function


class TestRequestPatch(unittest.TestCase):
    def test_raises_request_error(self) -> None:
        err = requests.exceptions.ConnectionError("down")
        request = construct_patched_request_function(max_retries=0, backoff_factor=0, timeout=1)
        with (
            patch.object(requests.Session, "get", side_effect=err),
            self.assertRaises(RequestError),
        ):
            request("get", "https://example.invalid")
