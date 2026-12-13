"""Send chat traffic to a running API, to fill the dashboard and trigger the alerts (README, "Test the alerts").

    python backend/scripts/demo_alerts.py                       # 6 questions the documents answer
    python backend/scripts/demo_alerts.py --off-topic           # questions they do not answer
    python backend/scripts/demo_alerts.py --rate down           # and rate each answer

Each run creates its own account, demo-alerts-<random>@example.com. Standard library only.
"""
import argparse
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

IN_SCOPE = [
    "Comment obtenir le label Startup en Tunisie ?",
    "Quelles sont les conditions pour obtenir le label Startup ?",
    "Comment immatriculer une entreprise au registre national des entreprises ?",
    "Quels sont les avantages du label Startup pour les fondateurs ?",
    "Quelle est la durée du label Startup ?",
    "Qu'est-ce que le congé pour la création d'une startup ?",
]
OFF_TOPIC = [
    "What is the best recipe for chocolate cake?",
    "Who won the 1998 football World Cup?",
    "How do I repair a flat bicycle tyre?",
    "What is the distance between the Earth and the Moon?",
    "Which phone has the best camera this year?",
    "How do I grow tomatoes on a balcony?",
]


def request(url: str, payload: dict | None = None, form: dict | None = None, token: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = None
    if payload is not None:
        data, headers["Content-Type"] = json.dumps(payload).encode(), "application/json"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=300) as response:
        return json.load(response)


def sign_in(api: str) -> str:
    name, password = f"demo-alerts-{secrets.token_hex(4)}", secrets.token_urlsafe(16)
    request(f"{api}/auth/signup", {"email": f"{name}@example.com", "username": name, "password": password})
    print(f"account: {name}@example.com")
    return request(f"{api}/auth/login", form={"username": name, "password": password})["access_token"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="dev 8000, staging 8100, prod 8200")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--off-topic", action="store_true")
    parser.add_argument("--rate", choices=("up", "down"), help="send this rating for each answer")
    args = parser.parse_args()

    api = args.api.rstrip("/") + "/api/v1"
    token = sign_in(api)
    questions = OFF_TOPIC if args.off_topic else IN_SCOPE
    outcomes: Counter = Counter()
    for number in range(args.count):
        question = questions[number % len(questions)]
        try:
            answer = request(f"{api}/chat", {"message": question}, token=token)
        except urllib.error.HTTPError as error:
            outcomes["error"] += 1
            print(f"{number + 1}/{args.count} HTTP {error.code}: {question}")
            continue
        outcomes[answer["status"]] += 1
        print(f"{number + 1}/{args.count} {answer['status']}, confidence {answer['confidence']}: {question}")
        if args.rate:
            request(f"{api}/ai/feedback", {"rating": args.rate, "message_id": answer["message_id"]}, token=token)
    print(dict(outcomes))


if __name__ == "__main__":
    main()
