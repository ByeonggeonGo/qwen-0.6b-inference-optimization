"""Benchmark prompts for speculative decoding: tasks of different character.

High-copy tasks reuse spans of the prompt (code edits, extraction, grounded QA, summaries); low-copy
tasks write new text (stories, explanations, math, translation). Prompt lookup can only draft
tokens that already appear in the context, so the speedup is expected to follow this split.
"""

CODE = '''def load_users(path):
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, email, age = line.split(",")
            data.append({"name": name.strip(), "email": email.strip(), "age": int(age)})
    return data


def adults(data, min_age=18):
    result = []
    for user in data:
        if user["age"] >= min_age:
            result.append(user)
    return result


def emails_by_domain(data):
    domains = {}
    for user in data:
        domain = user["email"].split("@")[1]
        domains.setdefault(domain, []).append(user["email"])
    return domains
'''

ARTICLE = (
    "The city council of Brookfield approved a new public transit plan on Tuesday after a debate "
    "that lasted more than six hours. The plan adds three bus rapid transit lines, extends the "
    "existing light rail line by 4.2 kilometers to the airport, and introduces a flat fare of "
    "1.50 dollars for all trips under 90 minutes. Supporters said the changes would cut average "
    "commute times by 18 percent and reduce traffic on the Harbor Bridge, which carries about "
    "120,000 vehicles a day. Opponents argued that the 640 million dollar budget relies too heavily "
    "on a state grant that has not been confirmed. Council member Rosa Delgado, who chairs the "
    "transportation committee, said construction of the first bus line would start in March and "
    "finish within two years, while the rail extension is expected to open in 2029. The council "
    "also voted to create a citizens' advisory board of twelve members to review progress every "
    "six months. Local business groups welcomed the decision, but the drivers' union warned that "
    "the plan does not say how many new drivers will be hired or how they will be trained."
)

LOG = (
    "2024-03-02 10:14:07 INFO  server started on port 8080 (workers=4)\n"
    "2024-03-02 10:15:31 WARN  slow query: SELECT * FROM orders WHERE status='open' took 2.4s\n"
    "2024-03-02 10:17:02 ERROR payment-service: timeout after 30s calling https://pay.example.com/charge\n"
    "2024-03-02 10:17:05 ERROR payment-service: timeout after 30s calling https://pay.example.com/charge\n"
    "2024-03-02 10:18:44 INFO  user 4411 logged in from 10.0.3.17\n"
    "2024-03-02 10:21:09 ERROR inventory-service: item 88213 not found in warehouse B\n"
    "2024-03-02 10:22:30 WARN  memory usage at 87% on worker 3\n"
    "2024-03-02 10:25:12 ERROR payment-service: timeout after 30s calling https://pay.example.com/charge\n"
)

KOREAN = (
    "지난주 서울에서 열린 국제 로봇 박람회에는 40개국에서 600개가 넘는 기업이 참가했다. "
    "가장 많은 관심을 받은 전시는 노인 돌봄용 로봇으로, 사용자의 표정과 목소리를 분석해 "
    "기분 변화를 알아차리고 가족에게 알림을 보내는 기능을 갖추고 있다. 주최 측은 나흘 동안 "
    "약 15만 명이 행사장을 찾았다고 밝혔다."
)

PROMPTS = [
    # name, character, user message
    ("code_edit", "copy",
     "Rename the variable `data` to `records` everywhere in the following Python code and add type "
     "hints to every function. Return the complete updated code only.\n\n```python\n" + CODE + "```"),
    ("json_extract", "copy",
     "Extract every ERROR line from this log as a JSON list of objects with the keys \"time\", "
     "\"service\" and \"message\". Output only the JSON.\n\n" + LOG),
    ("summarize", "copy",
     "Summarize the following news article in five bullet points, keeping all numbers.\n\n" + ARTICLE),
    ("grounded_qa", "copy",
     ARTICLE + "\n\nAnswer using only the article above: What does the plan include, how much does it "
     "cost, when will each part be finished, and what are the main objections? Quote the article where "
     "possible."),
    ("story", "new",
     "Write a short story (about 300 words) about a lighthouse keeper who finds a letter addressed to "
     "someone who died a hundred years ago."),
    ("explain", "new",
     "Explain how a hash table works: hashing, collisions, chaining versus open addressing, load "
     "factor and resizing. Include the time complexity of each operation."),
    ("math", "new",
     "A train leaves city A at 9:00 traveling at 80 km/h. Another train leaves city B, 300 km away, at "
     "10:00 traveling toward A at 100 km/h. At what time do they meet, and how far from A? Solve step "
     "by step."),
    ("translate", "new",
     "Translate the following Korean text into natural English.\n\n" + KOREAN),
]
