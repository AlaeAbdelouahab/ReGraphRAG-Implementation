"""Extraction automatique d'entites et de relations par LLM (comme dans l'article), puis comparaison
avec les triplets ecrits a la main.

    python -m src.llm_extraction extract --docs d5 d6     # appelle le LLM, ecrit data/auto/triplets_llm.json
    python -m src.llm_extraction compare --docs d5 d6     # compare avec data/triplets_manual.json

Les triplets produits ont le meme format que les triplets manuels :
    {head, relation, tail, doc_id, head_description, tail_description}
Le graphe manuel (data/processed/) n'est pas touche : il sert de reference.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "data" / "auto"

PROMPT = """You are building a knowledge graph from a technical text about the Linux kernel networking stack.
Extract the technical entities (protocols, data structures, functions, macros, flags, values, subsystems, tools)
and ALL the relations that the text explicitly states between them.

Be exhaustive: a paragraph usually contains 5 to 15 relations. Do not skip any sentence. Cover in particular: which function calls, registers, sets or discards what; verdicts, flags and
their effect; modes of operation; fields that belong to a header; what is mandatory or optional where;
causes and consequences (for example "when X reaches 0, the packet is discarded").

Rules:
- Use ONLY what the text says. Never add outside knowledge, and never mix facts of one entity into another.
- Ignore the organisation of the book (chapter numbers, author, reviewers); keep technical content.
- Entity names: the exact name used in the text, in the singular, without adding words such as "subsystem"
  or "protocol" unless the text uses them as part of the name. The same entity must always have the same name.
- Do not use very generic words as entities ("thing", "system", "book").
- Relation: a short snake_case verb phrase (calls, registers, sets, discards, is_member_of...). Direction matters: head -> tail.
- Each relation must use two entities from your list. At most 30 relations.
- For every entity, give a one-sentence description built ONLY from the text about that entity.
- Every identifier written in the text (constants such as NF_DROP, functions such as nf_register_hook(), fields,
  flags) must appear as an entity, with a relation that says what it does or what it belongs to.
- If the text gives an acronym, use only the acronym as the name ("IGMP", not "Internet Group Management Protocol (IGMP) protocol").

Answer with JSON only:
{{"entities": [{{"name": "...", "description": "..."}}],
  "relations": [{{"head": "...", "relation": "...", "tail": "..."}}]}}

TEXT:
{text}"""


# ---------------------------------------------------------------- LLM (meme appel que l'equipe : Gemini, JSON)
class DailyQuotaExceeded(Exception):
    """Quota journalier epuise : inutile de reessayer avant demain."""


def call_with_retries(fn, attempts=6, base_delay=10, sleep=time.sleep):
    """Reessaie : service surcharge (5xx), limite par minute (429) ou JSON invalide.
    Quota journalier epuise : arret immediat. Autres erreurs (cle invalide, requete incorrecte) : arret immediat."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg or "per day" in msg.lower():
                raise DailyQuotaExceeded(msg[:200]) from e
            code = getattr(e, "code", None)
            if code is None:
                code = next((c for c in (429, 500, 502, 503, 504) if str(c) in msg[:20]), None)
            reseau = (isinstance(e, (ConnectionError, TimeoutError, OSError))
          or type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2", "h11"))
            temporaire = (code in (429, 500, 502, 503, 504)
              or isinstance(e, json.JSONDecodeError)
              or reseau)
            if not temporaire or attempt == attempts - 1:
                raise
            wait = min(60, base_delay * 2 ** attempt)
            print(f"  essai {attempt + 1}/{attempts} echoue ({type(e).__name__}) : nouvel essai dans {wait} s")
            sleep(wait)
    

def make_gemini_llm(model=None):
    """Retourne llm(prompt) -> dict. La cle est lue dans .env (GEMINI_API_KEY), jamais dans le code."""
    from dotenv import load_dotenv
    from google import genai
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY introuvable : verifie ton fichier .env")
    client = genai.Client(api_key=key)
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")   # meme modele que l'equipe

    def llm(prompt):
        def call():
            r = client.models.generate_content(model=model, contents=prompt, config={
                "response_mime_type": "application/json", "temperature": 0})
            return json.loads(r.text)
        return call_with_retries(call)
    return llm


# ---------------------------------------------------------------- Extraction
def _snake(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def clean_result(res, doc_id):
    """JSON du LLM -> triplets propres ; ignore les relations incompletes, les boucles et les doublons."""
    if not isinstance(res, dict):
        return []
    desc = {str(e.get("name", "")).strip(): str(e.get("description", "")).strip()
            for e in res.get("entities", []) if isinstance(e, dict)}
    out, seen = [], set()
    for r in res.get("relations", []):
        if not isinstance(r, dict):
            continue
        h, t, rel = (str(r.get(k, "")).strip() for k in ("head", "tail", "relation"))
        rel = _snake(rel)
        if not (h and t and rel) or h.lower() == t.lower() or (h.lower(), rel, t.lower()) in seen:
            continue
        seen.add((h.lower(), rel, t.lower()))
        out.append({"head": h, "relation": rel, "tail": t, "doc_id": doc_id,
                    "head_description": desc.get(h, ""), "tail_description": desc.get(t, "")})
    return out


def split_chunks(text, max_words=180):
    """Decoupe un passage en morceaux d'environ max_words mots, sans couper un paragraphe.
    Un morceau plus court est lu en detail : le LLM omet moins de relations que sur tout le passage."""
    chunks, cur, n = [], [], 0
    for para in re.split(r"\n\s*\n", text):
        w = len(para.split())
        if cur and n + w > max_words:
            chunks.append("\n\n".join(cur))
            cur, n = [], 0
        if para.strip():
            cur.append(para.strip())
            n += w
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def extract_triplets(docs, llm, cache_path=AUTO / "llm_cache.json", refresh=False, max_calls=None, cache_only=False):
    """Un appel LLM par morceau ; reponses gardees dans un cache.
    max_calls : nombre maximal d'appels pour cette execution. Si le quota journalier est atteint,
    on s'arrete proprement : les morceaux deja en cache sont gardes, les autres seront faits au prochain lancement."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    triplets, seen = [], set()
    calls, stopped, missing = 0, False, 0
    for d in docs:
        for i, chunk in enumerate(split_chunks(d["text"]), start=1):
            key = d["doc_id"] + ":" + hashlib.md5((PROMPT + chunk).encode("utf-8")).hexdigest()[:10]
            if cache_only and key not in cache:     # mode --cache-only : on n'appelle jamais le LLM
                missing += 1
                continue
            if refresh or key not in cache:
                if stopped or (max_calls is not None and calls >= max_calls):
                    stopped = True
                    continue
                print(f"appel du LLM pour {d['doc_id']} (morceau {i}) ...")
                try:
                    cache[key] = llm(PROMPT.format(text=chunk))
                except DailyQuotaExceeded as e:
                    print(f"  quota journalier atteint, arret : {e}")
                    stopped = True
                    continue
                calls += 1
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            if key not in cache:
                continue
            for t in clean_result(cache[key], d["doc_id"]):
                k = (d["doc_id"], t["head"].lower(), t["relation"], t["tail"].lower())
                if k not in seen:
                    seen.add(k)
                    triplets.append(t)
    if missing:
              print(f"{missing} morceaux absents du cache, ignores (--cache-only).")
    if stopped:
        print("EXTRACTION INCOMPLETE : relance la meme commande quand le quota est revenu (le cache evite de tout refaire).")
    return triplets
    


# ---------------------------------------------------------------- Comparaison avec le graphe manuel
GENERIC_WORDS = {"subsystem", "protocol", "framework"}


def norm(name):
    """Nom normalise pour la comparaison : minuscules, sans (), singulier, sans mot generique.
    "IPsec subsystem" et "IPsec", "netfilter hooks callbacks" et "netfilter hook callback" donnent le meme nom."""
    words = re.findall(r"[a-z0-9_]+", str(name).lower())
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    return "_".join(w for w in words if w not in GENERIC_WORDS)


def compare(auto, manual, doc_ids=None):
    """Mesure l'accord entre extraction automatique et manuelle, sur les memes passages.

    - rappel : part des liens manuels (paire de noms, sans le sens) que le LLM a aussi trouves ;
    - accord : part des liens du LLM presents dans le manuel. Ce n'est PAS la precision : un lien
      absent du manuel peut etre juste. Il faut relire `unmatched` a la main pour la precision reelle.
    """
    if doc_ids:
        auto = [t for t in auto if t["doc_id"] in doc_ids]
        manual = [t for t in manual if t["doc_id"] in doc_ids]
    pair = lambda t: frozenset((norm(t["head"]), norm(t["tail"])))
    ents = lambda ts: {norm(x) for t in ts for x in (t["head"], t["tail"])}
    pa, pm = {pair(t) for t in auto}, {pair(t) for t in manual}
    ea, em = ents(auto), ents(manual)
    ratio = lambda a, b: round(len(a) / len(b), 3) if b else 0.0
    return {
        "passages": sorted(doc_ids) if doc_ids else "tous",
        "triplets_manuels": len(manual), "triplets_llm": len(auto),
        "entites_manuelles": len(em), "entites_llm": len(ea),
        "rappel_entites": ratio(ea & em, em), "accord_entites": ratio(ea & em, ea),
        "rappel_liens": ratio(pa & pm, pm), "accord_liens": ratio(pa & pm, pa),
        "unmatched": [t for t in auto if pair(t) not in pm],
        "missed": [t for t in manual if pair(t) not in pa],
    }


def write_review_file(unmatched, path):
    """CSV a remplir a la main : le lien du LLM est-il juste d'apres le texte ?
    Colonne 'type' : A = juste et nouveau, B = juste mais deja dans le manuel sous un autre nom, C = faux."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "head", "relation", "tail", "type (A/B/C)", "commentaire"])
        for t in unmatched:
            w.writerow([t["doc_id"], t["head"], t["relation"], t["tail"], "", ""])


# ---------------------------------------------------------------- Ligne de commande
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "compare"])
    ap.add_argument("--docs", nargs="*", help="doc_id a traiter (par defaut : tous)")
    ap.add_argument("--refresh", action="store_true", help="ignore le cache et rappelle le LLM")
    a = ap.parse_args()

    docs = json.loads((ROOT / "data" / "raw" / "documents.json").read_text(encoding="utf-8"))
    if a.docs:
        docs = [d for d in docs if d["doc_id"] in a.docs]
    ids = {d["doc_id"] for d in docs}
    out = AUTO / "triplets_llm.json"

    if a.cmd == "extract":
        triplets = extract_triplets(docs, make_gemini_llm(), refresh=a.refresh)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(triplets, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(triplets)} triplets -> {out.relative_to(ROOT)}")
    else:
        manual = json.loads((ROOT / "data" / "triplets_manual.json").read_text(encoding="utf-8"))
        res = compare(json.loads(out.read_text(encoding="utf-8")), manual, ids)
        unmatched, missed = res.pop("unmatched"), res.pop("missed")
        write_review_file(unmatched, ROOT / "results" / "auto_to_review.csv")
        write_review_file(missed, ROOT / "results" / "auto_missed.csv")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"{len(unmatched)} liens du LLM absents du manuel -> results/auto_to_review.csv (a relire)")
        print(f"{len(missed)} liens manuels non retrouves par le LLM -> results/auto_missed.csv")


if __name__ == "__main__":
    main()