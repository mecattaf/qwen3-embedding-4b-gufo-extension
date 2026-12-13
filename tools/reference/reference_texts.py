#!/usr/bin/env python3
"""Write tests/fixtures/reference_texts.json, the frozen text set.

128 texts, all written for this repository (no dataset text, so the fixture
carries no third-party license):

- 40 English search queries, embedded with the model's `query` prompt
  (config_sentence_transformers.json of Qwen/Qwen3-Embedding-8B @ 1d8ad4ca);
- 40 English passages, each answering the query of the same number, embedded
  with the `document` prompt (empty);
- 32 texts in 16 other languages: one query (English instruction, as the
  model card recommends) and one passage per language;
- 8 edge cases: code, JSON, a Markdown table, math, emoji, whitespace runs,
  literal special tokens, a single word;
- 8 long passages near the 8,192-token limit or over it, cut from shuffled
  passages at whitespace by token count.

Every text is NFC and none contains `</s>`, so the Hugging Face tokenizer used
here to size the long texts and llama.cpp give the same ids (tests/fixtures/
tokenizer_golden.json). The token counts recorded here are the Hugging Face
tokenizer's, EOS included; the reference capture records llama.cpp's own ids.

    python3 -I tools/reference/reference_texts.py \
        --tokenizer /path/to/Qwen3-Embedding-8B/tokenizer.json \
        --output tests/fixtures/reference_texts.json

Requires: tokenizers. Reads only tokenizer.json; checks its SHA-256.
"""
import argparse
import hashlib
import json
import random
import sys
import unicodedata

import tokenizers

REPO = "Qwen/Qwen3-Embedding-8B"
REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
TOKENIZER_SHA256 = "83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d"
EOS = 151643
MAX_TOKENS = 8192
PROMPTS = {
    "query": ("Instruct: Given a web search query, retrieve relevant passages "
              "that answer the query\nQuery:"),
    "document": "",
}
SEED = 20261210

# (topic, query, passage). The passage answers the query.
ENGLISH = [
    ("photosynthesis", "how do plants turn sunlight into energy",
     "Photosynthesis takes place in the chloroplasts of plant cells. Chlorophyll "
     "absorbs red and blue light, and that energy splits water molecules, "
     "releasing oxygen. The plant then uses carbon dioxide from the air to build "
     "glucose, which stores the energy in chemical bonds."),
    ("australia", "what is the capital city of Australia",
     "Canberra is the capital of Australia. It was chosen in 1908 as a compromise "
     "between Sydney and Melbourne, the two largest cities, and was designed from "
     "scratch by the American architects Walter Burley Griffin and Marion Mahony "
     "Griffin. Parliament first met there in 1927."),
    ("vaccines", "how do vaccines train the immune system",
     "A vaccine shows the immune system a harmless piece or copy of a pathogen, "
     "such as a protein or an inactivated virus. B cells learn to make antibodies "
     "against it and memory cells remain afterwards, so a later infection is "
     "recognised and fought off much faster."),
    ("python-tuple", "difference between a list and a tuple in Python",
     "In Python a list is mutable: you can append, remove or change its items. A "
     "tuple is immutable once created, which makes it hashable when its items are, "
     "so it can serve as a dictionary key. Tuples are also slightly smaller in "
     "memory and signal that the sequence should not change."),
    ("ww1", "main causes of the First World War",
     "Historians usually point to a mix of militarism, rival alliances, "
     "imperial competition and nationalism. The assassination of Archduke Franz "
     "Ferdinand in Sarajevo in June 1914 set off a chain of ultimatums and "
     "mobilisations that drew the alliance systems into war within weeks."),
    ("compound-interest", "how does compound interest work",
     "With compound interest, the interest earned in each period is added to the "
     "principal, so the next period earns interest on a larger balance. At 5% a "
     "year, 1,000 grows to about 1,629 after ten years, compared with 1,500 under "
     "simple interest."),
    ("altitude-boiling", "why does water boil at a lower temperature on mountains",
     "Water boils when its vapour pressure equals the air pressure around it. "
     "High up, the air pressure is lower, so less heat is needed: at 3,000 metres "
     "water boils at roughly 90 degrees Celsius, which is why pasta and beans take "
     "longer to cook there."),
    ("tcp-udp", "TCP vs UDP when to use which",
     "TCP provides a reliable, ordered byte stream with retransmission and "
     "congestion control, which suits web pages, email and file transfers. UDP "
     "sends independent datagrams without delivery guarantees and with less "
     "overhead, which suits live audio, video calls, games and DNS lookups."),
    ("dehydration", "early signs of dehydration in adults",
     "Early dehydration often shows as thirst, a dry mouth, dark yellow urine, "
     "headache and tiredness. Dizziness when standing up and reduced urination "
     "follow if fluid loss continues. Drinking water or an oral rehydration "
     "solution usually helps; confusion or fainting needs medical attention."),
    ("sourdough", "how to make a sourdough starter at home",
     "Mix equal weights of wholemeal flour and water in a jar and leave it loosely "
     "covered at room temperature. Each day discard about half and feed it fresh "
     "flour and water. After five to ten days it should rise reliably and smell "
     "pleasantly sour, ready for baking bread."),
    ("reef", "why is the Great Barrier Reef bleaching",
     "Coral bleaching happens when water stays unusually warm for weeks. Stressed "
     "corals expel the algae living in their tissue, which supply most of their "
     "food and colour, leaving white skeletons. Repeated marine heatwaves since "
     "2016 have bleached large parts of the Great Barrier Reef."),
    ("inflation", "what causes inflation",
     "Inflation is a general rise in prices over time. It can come from demand "
     "growing faster than supply, from higher costs such as energy or wages being "
     "passed on, or from expectations that prices will keep rising. Central banks "
     "usually respond by raising interest rates."),
    ("earthquakes", "what causes earthquakes",
     "The Earth's crust is broken into tectonic plates that move a few "
     "centimetres a year. Where plates meet, friction locks them together until the "
     "built-up strain is released suddenly along a fault. The energy travels as "
     "seismic waves, which we feel as shaking."),
    ("git-rebase", "git rebase vs merge explained",
     "git merge joins two branches with a merge commit and keeps the history as it "
     "happened. git rebase replays your commits on top of another branch, giving a "
     "linear history but rewriting commit hashes. Avoid rebasing commits that "
     "others have already pulled."),
    ("exercise", "health benefits of regular exercise",
     "Regular physical activity strengthens the heart and lungs, helps control "
     "weight and blood sugar, and lowers the risk of type 2 diabetes and some "
     "cancers. It also improves sleep and mood. Adults are advised to aim for at "
     "least 150 minutes of moderate activity a week."),
    ("offside", "offside rule in football explained simply",
     "A player is offside if, when a team-mate passes the ball, they are in the "
     "opponents' half and closer to the goal line than both the ball and the "
     "second-last defender. Being in that position is not an offence by itself; "
     "the player must also be involved in play."),
    ("black-holes", "how do black holes form",
     "Stellar black holes form when a star of more than about twenty solar masses "
     "runs out of fuel. Its core collapses under gravity and, if the remaining "
     "mass is large enough, nothing can stop the collapse, creating a region from "
     "which not even light can escape."),
    ("gdpr", "right to erasure under GDPR",
     "Article 17 of the General Data Protection Regulation lets people ask an "
     "organisation to delete their personal data, for example when it is no "
     "longer needed or consent is withdrawn. The right is not absolute: legal "
     "obligations or public interest can justify keeping the data."),
    ("us-bill", "how does a bill become law in the United States",
     "A bill must pass both the House of Representatives and the Senate in "
     "identical form. It then goes to the President, who can sign it into law or "
     "veto it. Congress can override a veto with a two-thirds vote in each "
     "chamber."),
    ("crispr", "what is CRISPR gene editing",
     "CRISPR-Cas9 is a tool adapted from a bacterial immune system. A guide RNA "
     "leads the Cas9 enzyme to a matching DNA sequence, where it cuts both "
     "strands. The cell's repair machinery then disables the gene or, given a "
     "template, inserts a corrected sequence."),
    ("moon-phases", "why does the moon have phases",
     "The Moon does not produce light; it reflects sunlight. As it orbits the "
     "Earth every 29.5 days, we see different fractions of its sunlit half, from "
     "new moon, when the lit side faces away from us, through the quarters to full "
     "moon."),
    ("ev-battery", "how fast do electric car batteries degrade",
     "Most electric car batteries lose capacity slowly, often around 1 to 2 "
     "percent a year. Frequent fast charging, very high temperatures and keeping "
     "the battery at 100 percent for long periods speed this up. Many makers "
     "guarantee 70 percent capacity for eight years."),
    ("aqueducts", "how did Roman aqueducts carry water",
     "Roman aqueducts moved water by gravity alone. Engineers built channels with "
     "a very gentle, steady downhill slope, sometimes only a few centimetres per "
     "hundred metres, using tunnels through hills and arched bridges across "
     "valleys to keep the gradient."),
    ("sql-index", "what does a database index do",
     "An index is a separate data structure, usually a B-tree, that keeps "
     "selected column values sorted with pointers to the rows. Queries filtering "
     "or sorting on those columns can find rows without scanning the whole table, "
     "at the cost of extra storage and slower writes."),
    ("caffeine", "how long does caffeine stay in your body",
     "Caffeine has a half-life of about five hours in healthy adults, so half of "
     "a morning coffee's caffeine is still present in the early afternoon. The "
     "half-life is longer during pregnancy and shorter in smokers, and it varies "
     "with genetics."),
    ("tides", "what causes ocean tides",
     "Tides are caused mainly by the Moon's gravity pulling on the oceans, with a "
     "smaller contribution from the Sun. Most coasts see two high tides a day. "
     "When the Sun and Moon line up, at new and full moon, the tidal range is "
     "largest; these are spring tides."),
    ("rust-borrow", "Rust ownership and borrowing explained",
     "In Rust every value has a single owner, and the value is dropped when the "
     "owner goes out of scope. Code can borrow a value through references: any "
     "number of shared references or exactly one mutable reference at a time. The "
     "compiler's borrow checker enforces these rules."),
    ("monarchs", "where do monarch butterflies migrate",
     "Each autumn, monarch butterflies from eastern North America fly up to 4,000 "
     "kilometres to overwinter in fir forests in the mountains of central Mexico. "
     "The return journey north in spring takes several generations, so no single "
     "butterfly completes the round trip."),
    ("aluminium", "energy saved by recycling aluminium cans",
     "Recycling aluminium uses about 95 percent less energy than producing it "
     "from bauxite ore, because remelting scrap avoids the electrolysis step. A "
     "used can can be back on the shelf as a new can in around two months, and "
     "the metal can be recycled indefinitely."),
    ("anc-headphones", "how do noise cancelling headphones work",
     "Active noise cancelling headphones use small microphones to pick up "
     "outside sound. A processor creates a signal with the opposite phase and "
     "plays it through the speakers, so the two waves cancel. It works best on "
     "steady low-frequency noise such as engines."),
    ("everest", "who first climbed Mount Everest",
     "Edmund Hillary from New Zealand and Tenzing Norgay, a Sherpa mountaineer "
     "from Nepal, reached the summit of Mount Everest on 29 May 1953 with a "
     "British expedition. The mountain is 8,849 metres high according to the "
     "2020 survey."),
    ("blood-types", "which blood type is the universal donor",
     "Type O negative red cells carry no A, B or RhD antigens, so they can be "
     "given to patients of any blood group in an emergency. For plasma the "
     "situation is reversed: AB plasma contains no anti-A or anti-B antibodies "
     "and is the universal plasma donor."),
    ("http-410", "HTTP 404 vs 410 status code",
     "A 404 Not Found response says the server cannot find the resource, without "
     "saying whether that is permanent. A 410 Gone response states that the "
     "resource existed but was removed on purpose and will not return, so search "
     "engines may drop it sooner."),
    ("blue-sky", "why is the sky blue",
     "Sunlight contains all colours. Air molecules scatter shorter blue "
     "wavelengths much more strongly than longer red ones, an effect called "
     "Rayleigh scattering, so blue light reaches our eyes from every direction of "
     "the sky. At sunset the light crosses more air and looks red."),
    ("globe-theatre", "history of the Globe Theatre in London",
     "The Globe Theatre was built in 1599 on the south bank of the Thames by "
     "Shakespeare's company, the Lord Chamberlain's Men. It burned down in 1613 "
     "when a cannon set the thatched roof alight. A reconstruction opened close "
     "to the original site in 1997."),
    ("docker-vm", "container vs virtual machine difference",
     "A virtual machine emulates a whole computer and runs its own operating "
     "system kernel on a hypervisor. A container shares the host's kernel and "
     "isolates processes with namespaces and cgroups, so it starts in seconds and "
     "uses far less memory, but gives weaker isolation."),
    ("glaciers", "why are glaciers retreating",
     "Glaciers retreat when more ice melts in summer than snow adds in winter. "
     "Rising air temperatures have tipped this balance for most mountain glaciers "
     "since the late nineteenth century, and the Alps have lost more than half of "
     "their ice volume."),
    ("waggle-dance", "what is the honeybee waggle dance",
     "A forager bee that finds a good food source performs a waggle dance on the "
     "comb. The angle of the waggle run relative to vertical shows the direction "
     "of the food relative to the sun, and the length of the run tells the "
     "distance."),
    ("iso-8601", "ISO 8601 date and time format",
     "ISO 8601 writes dates from the largest unit to the smallest, as "
     "2026-12-10, so text sorting matches time order. Times use a 24-hour clock, "
     "such as 14:30:00, and a full timestamp joins both with a T and may add an "
     "offset: 2026-12-10T14:30:00+01:00."),
    ("microplastics", "where do microplastics in the ocean come from",
     "Microplastics are plastic pieces smaller than five millimetres. Many come "
     "from larger litter breaking down in sunlight and waves; others are shed by "
     "synthetic clothing in the wash, by car tyres wearing on roads, or were "
     "made small, such as industrial pellets."),
]

# (language, query, passage).
MULTILINGUAL = [
    ("zh", "如何泡一杯好喝的绿茶？",
     "泡绿茶时，水温最好控制在八十度左右，沸水会把茶叶烫熟，使茶汤发苦。"
     "先用少量热水温杯，再放入茶叶，静置两到三分钟后即可饮用。"),
    ("ja", "東京から京都まで新幹線でどのくらいかかりますか",
     "東海道新幹線の「のぞみ」を利用すると、東京駅から京都駅までは約二時間十五分です。"
     "混雑する時期には、指定席を早めに予約することをおすすめします。"),
    ("ko", "김치는 어떻게 발효되나요?",
     "김치는 배추를 소금에 절인 뒤 고춧가루, 마늘, 젓갈 등으로 버무려 만든다. "
     "유산균이 당을 분해하면서 젖산이 생기고, 이 과정에서 특유의 새콤한 맛이 난다."),
    ("ar", "ما هي فوائد شرب الماء بانتظام؟",
     "يساعد شرب الماء بانتظام على تنظيم درجة حرارة الجسم ونقل العناصر الغذائية "
     "إلى الخلايا. كما يحسن التركيز ويقلل الشعور بالتعب خلال اليوم."),
    ("hi", "भारत की राजधानी कौन सी है?",
     "नई दिल्ली भारत की राजधानी है। यहाँ संसद भवन, राष्ट्रपति भवन और सर्वोच्च "
     "न्यायालय स्थित हैं। यह शहर यमुना नदी के किनारे बसा है।"),
    ("ru", "Почему небо голубое?",
     "Небо кажется голубым из-за рэлеевского рассеяния: молекулы воздуха сильнее "
     "рассеивают коротковолновый синий свет, чем красный. Поэтому днём рассеянный "
     "свет приходит к нам со всех сторон неба."),
    ("de", "Wie funktioniert die Mülltrennung in Deutschland?",
     "In Deutschland werden Abfälle nach Papier, Verpackungen, Bioabfall, Glas und "
     "Restmüll getrennt. Für viele Plastikflaschen gibt es zusätzlich ein "
     "Pfandsystem, bei dem man das Geld im Supermarkt zurückbekommt."),
    ("fr", "Quelle est la meilleure saison pour visiter la Provence ?",
     "La fin du printemps et le début de l'été sont idéals pour visiter la "
     "Provence : les champs de lavande fleurissent en juin et juillet, et les "
     "marchés de village sont très animés."),
    ("es", "¿Cuál es la montaña más alta de América del Sur?",
     "El Aconcagua, situado en la provincia argentina de Mendoza, es la montaña más "
     "alta de América del Sur, con unos 6961 metros de altura. Es un destino "
     "popular para montañistas de todo el mundo."),
    ("pt", "Como cuidar de uma planta suculenta em casa?",
     "As suculentas precisam de bastante luz e de pouca água. Regue apenas quando "
     "o substrato estiver completamente seco e use vasos com furos para evitar o "
     "acúmulo de umidade nas raízes."),
    ("tr", "İstanbul Boğazı hangi denizleri birbirine bağlar?",
     "İstanbul Boğazı, Karadeniz'i Marmara Denizi'ne bağlar ve şehri Avrupa ve "
     "Asya yakalarına ayırır. Boğaz üzerinde üç büyük köprü bulunmaktadır."),
    ("vi", "Phở bò được nấu như thế nào?",
     "Nước dùng phở bò được ninh từ xương bò trong nhiều giờ cùng gừng nướng, "
     "hành nướng, quế và hoa hồi. Bánh phở được trụng qua nước sôi rồi chan nước "
     "dùng nóng và thêm thịt bò thái mỏng."),
    ("th", "วิธีทำต้มยำกุ้งแบบง่าย",
     "ต้มยำกุ้งทำจากน้ำซุปที่ใส่ตะไคร้ ข่า และใบมะกรูด จากนั้นใส่กุ้ง เห็ด "
     "น้ำปลา น้ำมะนาว และพริก เพื่อให้ได้รสเปรี้ยวเผ็ดกลมกล่อม"),
    ("he", "איך מכינים חומוס בבית?",
     "מבשלים גרגרי חומוס עד שהם רכים מאוד, ואז טוחנים אותם עם טחינה, מיץ לימון, "
     "שום ומלח. מוסיפים מעט ממי הבישול עד שמתקבל מרקם חלק."),
    ("el", "Ποια είναι η ιστορία της Ακρόπολης;",
     "Η Ακρόπολη της Αθήνας είναι ένας βράχος πάνω από την πόλη, όπου τον πέμπτο "
     "αιώνα π.Χ. χτίστηκε ο Παρθενώνας προς τιμήν της θεάς Αθηνάς."),
    ("sw", "Mlima Kilimanjaro uko wapi?",
     "Mlima Kilimanjaro uko kaskazini mwa Tanzania, karibu na mpaka wa Kenya. Ndio "
     "mlima mrefu zaidi barani Afrika, wenye urefu wa takriban mita 5895 juu ya "
     "usawa wa bahari."),
]

EDGE = [
    ("code",
     "def fibonacci(n: int) -> list[int]:\n"
     "    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n"
     "    a, b = 0, 1\n"
     "    out = []\n"
     "    for _ in range(n):\n"
     "        out.append(a)\n"
     "        a, b = b, a + b\n"
     "    return out\n"),
    ("json",
     '{"id": 4821, "name": "Widget", "tags": ["blue", "small"], '
     '"price": {"amount": 19.99, "currency": "EUR"}, "in_stock": true}'),
    ("markdown",
     "| Planet | Moons | Day length |\n"
     "|---|---:|---|\n"
     "| Mars | 2 | 24 h 37 min |\n"
     "| Jupiter | 95 | 9 h 56 min |\n"),
    ("math",
     "Euler's identity e^{i\\pi} + 1 = 0 links five constants; "
     "\\int_0^1 x^2 \\, dx = 1/3 and ∑_{k=1}^{n} k = n(n+1)/2 for n ≥ 1."),
    ("emoji",
     "Trip recap \U0001F3D4️\U0001F6B5‍♀️: 42 km, 1,250 m of "
     "climbing, two flat tyres \U0001F605 and the best café au lait ☕ at "
     "the summit hut!"),
    ("whitespace",
     "  Leading spaces,\ttabs\tbetween words,\n\n\nblank lines,\r\na Windows line "
     "ending and trailing spaces   "),
    ("special-tokens",
     "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>"),
    ("single-word", "Serendipity"),
]

# (id, source, target tokens incl. EOS, seed, truncate). `source` "en" uses the
# English passages, "mix" the English and other-language passages. A target
# of None keeps the whole joined text (over the limit, truncated on capture).
LONG = [
    ("long-en-1k", "en", 1024, 1, False),
    ("long-mix-1k", "mix", 1024, 2, False),
    ("long-en-2k", "en", 2048, 3, False),
    ("long-mix-4k", "mix", 4096, 4, False),
    ("long-en-near-7900", "en", 7900, 5, False),
    ("long-mix-near-8100", "mix", 8100, 6, False),
    ("long-en-limit-8192", "en", 8192, 7, False),
    ("long-en-over", "en", None, 8, True),
]
LONG_OVER_ROUNDS = 4  # passes over the shuffled passages for "long-en-over"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def long_source(kind, rng, rounds):
    passages = [p for _, _, p in ENGLISH]
    if kind == "mix":
        passages += [p for _, _, p in MULTILINGUAL]
    out = []
    for _ in range(rounds):
        order = list(passages)
        rng.shuffle(order)
        out.extend(order)
    return "\n\n".join(out)


def cut_to_tokens(tokenizer, text, target):
    """The longest prefix ending before a whitespace with <= target ids."""
    def count(prefix):
        return len(tokenizer.encode(prefix).ids)
    cuts = [i for i, c in enumerate(text) if c in " \n"]
    lo, hi = 0, len(cuts) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        n = count(text[:cuts[mid]])
        if n <= target:
            best = cuts[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise SystemExit(f"cannot cut to {target} tokens")
    return text[:best]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.tokenizer, "rb") as f:
        data = f.read()
    if sha256(data) != TOKENIZER_SHA256:
        raise SystemExit("tokenizer.json SHA-256 differs from the pinned file")
    tokenizer = tokenizers.Tokenizer.from_str(data.decode("utf-8"))

    texts = []

    def add(entry):
        text = PROMPTS[entry["prompt_name"]] + entry["input"]
        if not unicodedata.is_normalized("NFC", text):
            raise SystemExit(f"{entry['id']} is not NFC")
        if "</s>" in text:
            raise SystemExit(f"{entry['id']} contains </s>")
        ids = tokenizer.encode(text).ids
        entry["text"] = text
        entry["hf_tokens"] = len(ids)
        entry.setdefault("truncate", False)
        if len(ids) > MAX_TOKENS and not entry["truncate"]:
            raise SystemExit(f"{entry['id']} has {len(ids)} tokens")
        texts.append(entry)

    for i, (topic, query, _) in enumerate(ENGLISH):
        add({"id": f"q-en-{i:02d}", "group": "query", "lang": "en", "topic": topic,
             "prompt_name": "query", "input": query, "pair": f"d-en-{i:02d}"})
    for i, (topic, _, passage) in enumerate(ENGLISH):
        add({"id": f"d-en-{i:02d}", "group": "document", "lang": "en", "topic": topic,
             "prompt_name": "document", "input": passage, "pair": f"q-en-{i:02d}"})
    for lang, query, passage in MULTILINGUAL:
        add({"id": f"q-{lang}", "group": "multilingual", "lang": lang,
             "prompt_name": "query", "input": query, "pair": f"d-{lang}"})
        add({"id": f"d-{lang}", "group": "multilingual", "lang": lang,
             "prompt_name": "document", "input": passage, "pair": f"q-{lang}"})
    for name, text in EDGE:
        add({"id": f"e-{name}", "group": "edge", "lang": "", "prompt_name": "document",
             "input": text})
    for name, kind, target, seed, truncate in LONG:
        rng = random.Random(SEED + seed)
        rounds = LONG_OVER_ROUNDS if target is None else 1 + target // 2000
        text = long_source(kind, rng, rounds)
        if target is not None:
            text = cut_to_tokens(tokenizer, text, target)
        add({"id": name, "group": "long", "lang": kind, "prompt_name": "document",
             "input": text, "truncate": truncate})

    if len(texts) != 128 or len({t["id"] for t in texts}) != 128:
        raise SystemExit(f"expected 128 unique texts, got {len(texts)}")
    for index, entry in enumerate(texts):
        entry["index"] = index
        entry["text_sha256"] = sha256(entry["text"].encode("utf-8"))
    out = {
        "schema": "qwen3_embedding_8b.reference-texts.v1",
        "generator": "tools/reference/reference_texts.py",
        "seed": SEED,
        "prompts": {
            "source": f"{REPO}@{REVISION} config_sentence_transformers.json",
            **PROMPTS,
        },
        "text_rule": "text = prompts[prompt_name] + input; texts with truncate keep "
                     "the first 8191 ids and the EOS",
        "hf_tokens": f"Hugging Face tokenizers {tokenizers.__version__} on "
                     f"{REPO}@{REVISION} tokenizer.json (sha256 {TOKENIZER_SHA256}), "
                     "EOS included; for sizing only",
        "texts": [{k: entry[k] for k in ("index", "id", "group", "lang", "prompt_name",
                                         "input", "truncate", "hf_tokens",
                                         "text_sha256", *(("topic",) if "topic" in entry else ()),
                                         *(("pair",) if "pair" in entry else ()))}
                  for entry in texts],
    }
    body = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(body)
    counts = {}
    for entry in texts:
        counts[entry["group"]] = counts.get(entry["group"], 0) + 1
    print(f"wrote {args.output}: {len(texts)} texts {counts}, "
          f"sha256 {sha256(body.encode('utf-8'))}")
    for entry in texts:
        if entry["group"] == "long":
            print(f"  {entry['id']}: {entry['hf_tokens']} tokens, "
                  f"{len(entry['input'])} chars, truncate={entry['truncate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
