"""Write synthetic customer-support tickets (no real people or data)."""

import argparse
import csv
import random

TOPICS = {
    "billing": ("Charged twice this month", "I refunded the duplicate charge."),
    "login": ("I cannot log in to my account", "Use the reset link we just sent."),
    "export": ("The data export never finishes", "Try a smaller date range; a fix is planned."),
    "shipping": ("My order has not arrived", "The parcel is delayed; here is the tracking page."),
    "api": ("The API returns error 429", "You hit the rate limit; retry with backoff."),
}


def rows(count: int, seed: int):
    rng = random.Random(seed)
    made = []
    for number in range(1, count + 1):
        category = rng.choice(list(TOPICS))
        question, answer = TOPICS[category]
        body = f"{question}. Order {rng.randrange(1000, 9999)}, since day {rng.randrange(1, 28)}."
        if number % 7 == 0:
            body += f" Contact me at user{number}@example.com."
        if number % 11 == 0:
            body += " Call (555) 010-%04d." % rng.randrange(10000)
        record = {"ticket_id": number, "category": category, "customer_message": body,
                  "agent_reply": "" if number % 23 == 0 else answer,
                  "priority": rng.choice([1, 2, 3])}
        made.append(record)
        if number % 13 == 0:
            made.append(dict(record))  # exact duplicate
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    data = rows(args.rows, args.seed)
    with open(args.output, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(f"wrote {len(data)} rows to {args.output}")


if __name__ == "__main__":
    main()
