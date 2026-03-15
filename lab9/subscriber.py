import json
import paho.mqtt.client as mqtt


BROKER = "mqtt-broker"
PORT = 1883
TOPIC = "jenkins/pipeline/results"


def on_connect(client, userdata, flags, rc):
    print(f"Connected with result code {rc}")
    client.subscribe(TOPIC)
    print(f"Subscribed to topic: {TOPIC}")


def on_message(client, userdata, msg):
    print("\nMessage received")
    print(f"Topic: {msg.topic}")
    payload = msg.payload.decode("utf-8")
    print(f"Raw payload: {payload}")

    try:
        data = json.loads(payload)
        print("Decoded JSON:")
        for key, value in data.items():
            print(f"  {key}: {value}")
    except json.JSONDecodeError:
        print("Payload is not valid JSON")


def main():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(BROKER, PORT, 60)
    client.loop_forever()


if __name__ == "__main__":
    main()