import json
import time
import paho.mqtt.client as mqtt

BROKER = "mqtt-broker"
PORT   = 1883
TOPIC  = "jenkins/pipeline/results"


def on_connect(client, userdata, flags, reason_code, properties):
    print(f"Connected to broker ({reason_code})")
    client.subscribe(TOPIC)
    print(f"Subscribed to: {TOPIC}")
    print("Waiting for Jenkins pipeline result...\n")


def on_message(client, userdata, msg):
    print(f"Message received on topic: {msg.topic}")
    print("-" * 60)
    payload = msg.payload.decode("utf-8")

    try:
        data = json.loads(payload)
        print(f"Pipeline : {data.get('pipeline',  'N/A')}")
        print(f"Job      : {data.get('job',       'N/A')}")
        print(f"Build    : #{data.get('build',    'N/A')}")
        print(f"Host     : {data.get('host',      'N/A')}")
        print(f"Result   : {data.get('overall',   'N/A')}")
        print(f"\nFiles checked:")
        for f in data.get("files_checked", []):
            print(f"  - {f}")
        print(f"\nReport excerpt:")
        print(f"  {data.get('report_excerpt', '')}")
    except json.JSONDecodeError:
        print("Raw payload (not JSON):")
        print(payload)

    print("-" * 60)
    print("Message processed. Stopping subscriber.")
    client.loop_stop()
    client.disconnect()


def main():
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT, 60)
    client.loop_start()

    # Wait for message or timeout after 3 minutes
    timeout = time.time() + 180
    while client.is_connected() and time.time() < timeout:
        time.sleep(0.1)

    if time.time() >= timeout:
        print("Timed out waiting for message.")
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
