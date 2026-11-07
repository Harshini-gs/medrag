from Bio import Entrez
import json, time

Entrez.email = "shivakumarharshini4@gmail.com"   # ← put your real email here

QUERIES = [
    "type 2 diabetes treatment",
    "hypertension management",
    "myocardial infarction diagnosis",
    "asthma therapy",
    "chronic kidney disease",
]

PER_QUERY = 400
abstracts = []

for q in QUERIES:
    print(f"Searching: {q}")
    handle = Entrez.esearch(db="pubmed", term=q, retmax=PER_QUERY)
    ids = Entrez.read(handle)["IdList"]
    handle.close()

    handle = Entrez.efetch(db="pubmed", id=ids, rettype="abstract", retmode="xml")
    records = Entrez.read(handle)
    handle.close()

    for art in records["PubmedArticle"]:
        try:
            a = art["MedlineCitation"]["Article"]
            text = " ".join(str(p) for p in a["Abstract"]["AbstractText"])
            abstracts.append({
                "pmid": str(art["MedlineCitation"]["PMID"]),
                "title": str(a["ArticleTitle"]),
                "text": text,
                "query": q,
            })
        except KeyError:
            continue

    time.sleep(1)

unique = {a["pmid"]: a for a in abstracts}
abstracts = list(unique.values())

with open("abstracts.json", "w", encoding="utf-8") as f:
    json.dump(abstracts, f, indent=2)

print(f"\nSaved {len(abstracts)} abstracts to abstracts.json")