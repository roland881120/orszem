import time

from orszem.onvif_ev import TapoEvents, parse_notifications

PULL = b'''<?xml version="1.0"?><env:Envelope xmlns:env="http://www.w3.org/2003/05/soap-envelope"
 xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2" xmlns:tt="http://www.onvif.org/ver10/schema"><env:Body>
<tev:PullMessagesResponse xmlns:tev="http://www.onvif.org/ver10/events/wsdl">
<wsnt:NotificationMessage><wsnt:Topic Dialect="x">tns1:RuleEngine/CellMotionDetector/Motion</wsnt:Topic>
<wsnt:Message><tt:Message UtcTime="2026-12-17T05:10:00Z"><tt:Source/><tt:Data>
<tt:SimpleItem Name="IsMotion" Value="true"/></tt:Data></tt:Message></wsnt:Message></wsnt:NotificationMessage>
<wsnt:NotificationMessage><wsnt:Topic Dialect="x">tns1:RuleEngine/PeopleDetector/People</wsnt:Topic>
<wsnt:Message><tt:Message UtcTime="2026-12-17T05:10:01Z"><tt:Data>
<tt:SimpleItem Name="IsPeople" Value="true"/></tt:Data></tt:Message></wsnt:Message></wsnt:NotificationMessage>
</tev:PullMessagesResponse></env:Body></env:Envelope>'''

DT = b'''<?xml version="1.0"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>
<GetSystemDateAndTimeResponse><SystemDateAndTime><UTCDateTime><Time><Hour>5</Hour><Minute>10</Minute><Second>0</Second>
</Time><Date><Year>2026</Year><Month>12</Month><Day>17</Day></Date></UTCDateTime></SystemDateAndTime>
</GetSystemDateAndTimeResponse></s:Body></s:Envelope>'''
CAP = b'''<?xml version="1.0"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body><R><Capabilities>
<Events><XAddr>http://10.0.0.5:2020/onvif/service</XAddr></Events></Capabilities></R></s:Body></s:Envelope>'''
SUB = b'''<?xml version="1.0"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
 xmlns:wsa="http://www.w3.org/2005/08/addressing"><s:Body><R><SubscriptionReference>
<wsa:Address>http://10.0.0.5:1024/event-1024_1024</wsa:Address></SubscriptionReference></R></s:Body></s:Envelope>'''


class R:
    def __init__(self, c, code=200):
        self.content, self.status_code = c, code


class Sess:
    def __init__(self):
        self.calls = []

    def post(self, url, data=None, headers=None, timeout=None):
        body = data.decode()
        self.calls.append((url, body))
        if "GetSystemDateAndTime" in body:
            assert "UsernameToken" not in body
            return R(DT)
        assert "PasswordDigest" in body and "<Username>admin</Username>" in body
        if "GetCapabilities" in body:
            return R(CAP)
        if "CreatePullPointSubscription" in body:
            return R(SUB)
        if "PullMessages" in body:
            assert url == "http://10.0.0.5:1024/event-1024_1024" and "<a:To" in body
            return R(PULL)
        return R(b"<x/>")


def test_parse_notifications():
    n = parse_notifications(PULL)
    assert n[0] == ("tns1:RuleEngine/CellMotionDetector/Motion", {"IsMotion": "true"})
    assert n[1][1] == {"IsPeople": "true"}


def test_subscribe_pull_and_people_window():
    t = TapoEvents({"id": "k1", "ip": "10.0.0.5", "username": "admin", "password": "pw"}, "Udvar", session=Sess())
    assert t.people_between(0, time.time()) is None            # még nincs kapcsolat
    t._subscribe()
    t.connected = True
    t._pull()
    now = time.time()
    assert t.people_supported and t.people_between(now - 5, now + 5) is True
    assert t.motion_between(now - 5, now + 5) is True
    t.handle("tns1:RuleEngine/PeopleDetector/People", {"IsPeople": "false"}, now + 10)
    assert t.people_between(now + 20, now + 30) is False
    assert t.status() == "mozgás + ember"


def test_motion_only_camera_gives_no_people_verdict():
    t = TapoEvents({"id": "k1", "ip": "10.0.0.5", "username": "admin", "password": "pw"}, "Utcafront")
    t.connected = True
    t.handle("tns1:RuleEngine/CellMotionDetector/Motion", {"IsMotion": "true"}, time.time())
    assert t.people_between(0, time.time() + 1) is None and t.status() == "csak mozgás"
