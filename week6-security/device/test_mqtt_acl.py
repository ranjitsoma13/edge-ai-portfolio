#!/usr/bin/env python3
"""Check the broker's per-client topic rules (week 6). Run on the Jetson as the user who owns
the credential files. Publishes "acl-test" as the detector to its own and to forbidden
topics, and listens as the voice assistant to see what is actually delivered."""
import json, time, os, paho.mqtt.client as mqtt
det = json.load(open("/etc/edge-ota/mqtt-detector.json"))
voice = json.load(open(os.path.expanduser("~/.config/edge-voice/mqtt.json")))
def client(cid, cred):
    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, protocol=mqtt.MQTTv5)
    cl.username_pw_set(cred["username"], cred["password"]); cl.connect("localhost", 1883); cl.loop_start(); return cl
seen, acks = [], {}
v = client("acl-listen", voice)
v.on_message = lambda c, u, m: m.payload == b"acl-test" and seen.append(m.topic)
v.on_publish = lambda c, u, mid, rc, p: acks.update({("v", mid): str(rc)})
v.subscribe([("edge/soma/#", 1), ("edge/other/#", 1)]); time.sleep(1)
d = client("acl-pub", det)
d.on_publish = lambda c, u, mid, rc, p: acks.update({mid: str(rc)})
tests = ["edge/soma/scene", "edge/soma/ota", "edge/soma/voice", "edge/other/detections"]
mids = {t: d.publish(t, "acl-test", qos=1).mid for t in tests}
time.sleep(2)
for t in tests:
    print(f"soma-detector publish {t:24s} broker: {acks.get(mids[t]):16s} delivered: {t in seen}")
m = v.publish("edge/soma/detections", "acl-test", qos=1).mid; time.sleep(1.5)
print(f"soma-voice    publish {'edge/soma/detections':24s} broker: {acks.get(('v', m))}")
for c in (v, d): c.loop_stop(); c.disconnect()
