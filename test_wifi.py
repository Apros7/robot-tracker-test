import unittest
from unittest import mock

import wifi

LIST = """ :Cafe\\: Guest:40:--
*:TP-Link_9274:77:WPA2
 :TP-Link_9274:30:WPA2
 :Plant-WiFi:65:WPA1 WPA2
 :Plant-WiFi:80:WPA1 WPA2
 :Office:55:WPA2 802.1X
 ::90:WPA2
"""


class ParseTest(unittest.TestCase):
    def test_split_terse_handles_escapes(self):
        self.assertEqual(wifi.split_terse("a\\:b:c\\\\d:"), ["a:b", "c\\d", ""])

    def test_list_one_per_ssid_in_use_first_hidden_dropped(self):
        nets = wifi.parse_list(LIST, known={"Plant-WiFi"})
        self.assertEqual([n["ssid"] for n in nets], ["TP-Link_9274", "Plant-WiFi", "Office", "Cafe: Guest"])
        self.assertEqual((nets[0]["in_use"], nets[0]["signal"]), (True, 77))   # the access point in use, not the stronger copy
        self.assertEqual((nets[1]["signal"], nets[1]["known"]), (80, True))
        self.assertTrue(nets[2]["enterprise"])
        self.assertFalse(nets[3]["secure"])


class ConnectTest(unittest.TestCase):
    def run_connect(self, results, saved_before, saved_after, password="pw"):
        calls = []

        def fake(args, timeout=30):
            calls.append(args)
            return results.pop(0)
        saved = iter([saved_before, saved_after])
        with mock.patch.object(wifi, "_nmcli", fake), mock.patch.object(wifi, "device", return_value="wlan0"), \
                mock.patch.object(wifi, "saved", lambda: next(saved)), \
                mock.patch.object(wifi, "status", return_value={"device": "wlan0", "ssid": "Plant", "ip": "192.168.1.20"}):
            return wifi.connect("Plant", password), calls

    def test_new_network_with_password(self):
        (ok, text), calls = self.run_connect([(0, "", "")], set(), {"Plant"})
        self.assertTrue(ok)
        self.assertEqual(text, "Connected to Plant · 192.168.1.20")
        self.assertEqual(calls[0][-4:], ["ifname", "wlan0", "password", "pw"])

    def test_wrong_password_profile_deleted(self):
        err = "Error: Connection activation failed: Secrets were required, but not provided."
        (ok, text), calls = self.run_connect([(4, "", err), (0, "", "")], set(), {"Plant"})
        self.assertFalse(ok)
        self.assertIn("wrong password", text)
        self.assertEqual(calls[1], ["connection", "delete", "id", "Plant"])

    def test_saved_network_failure_keeps_its_profile(self):
        (ok, _), calls = self.run_connect([(4, "", "Error: timeout")], {"Plant"}, {"Plant"}, password=None)
        self.assertFalse(ok)
        self.assertEqual(calls[0][-4:], ["connection", "up", "id", "Plant"])
        self.assertEqual(len(calls), 1)   # nothing deleted


if __name__ == "__main__":
    unittest.main()
