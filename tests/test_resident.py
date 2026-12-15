import unittest
from metalport.resident import ResidentCache


class Residency(unittest.TestCase):
    def test_scoped(self):
        with ResidentCache("text","model") as cache:
            key = ("fox","blur")
            x, hit = cache.get("text",key,object)
            self.assertFalse(hit)
            self.assertEqual(cache.get("text",key,object),(x,True))
            self.assertIsNot(cache.get("model",key,object)[0],x)
            self.assertFalse(cache.get("text",("fox","bad"),object)[1])
            self.assertIsNot(cache.get("text",key,object)[0],x)
            with self.assertRaises(KeyError):
                cache.get("unknown",key,object)
        self.assertFalse(cache.get("text",key,object)[1])

    def test_failed_replacement(self):
        cache = ResidentCache("model")
        cache.get("model","original",object)
        with self.assertRaises(ValueError):
            cache.get("model","new",lambda: int("xyz"))
        self.assertFalse(cache.get("model","original",object)[1])
