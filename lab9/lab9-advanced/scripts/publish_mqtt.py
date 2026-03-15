import json, os, time
import paho.mqtt.client as mqtt

with open("results/summary.json") as f:
    summary = json.load(f)

BROKER = os.environ.get("MQTT_BROKER", "mqtt-broker")
PORT   = int(os.environ.get("MQTT_PORT",  "1883"))
TOPIC  = os.environ.get("MQTT_TOPIC",  "jenkins/pipeline/results")

connected = []

def on_connect(client, userdata, flags, reason_code, properties):
    connected.append(True)

client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.connect(BROKER, PORT, 60)
client.loop_start()

deadline = time.time() + 10
while not connected and time.time() < deadline:
    time.sleep(0.1)

client.publish(TOPIC, json.dumps(summary), qos=1, retain=False)
time.sleep(1)
client.loop_stop()
client.disconnect()
print(f"Published to {TOPIC}:")
print(json.dumps(summary, indent=2))
