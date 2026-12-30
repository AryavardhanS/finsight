"""Point-in-time immutable evidence store; no arbitrary SQL from the model."""
from dataclasses import dataclass, asdict
from decimal import Decimal
from datetime import date
from pathlib import Path
import csv, json, hashlib

DATA = Path(__file__).parent / "data"
METRICS = ('revenue','operating_expenses','operating_income','net_income','operating_cash_flow','capex',
           'assets','liabilities','equity','current_assets','current_liabilities','cash','receivables','temporary_equity')

@dataclass(frozen=True)
class Fact:
    ticker: str
    company: str
    metric: str
    year: int
    value: Decimal
    unit: str
    filed: str
    accession: str
    source: str
    section: str
    note: str = ''
    @property
    def id(self):
        key = f"{self.ticker}|{self.metric}|{self.year}|{self.accession}|{self.unit}"
        return "F-" + hashlib.sha256(key.encode()).hexdigest()[:14]
    def public(self):
        d = asdict(self)
        d["value"] = str(self.value); d["id"] = self.id
        return d

class MissingEvidence(ValueError): pass

class Store:
    def __init__(self, facts_path=DATA/'facts.csv', notes_path=DATA/'notes.json'):
        self.facts = []
        ids = set()
        with Path(facts_path).open(encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                r['year'] = int(r['year']); r['value'] = Decimal(r['value'])
                fact = Fact(**r)
                date.fromisoformat(fact.filed)
                if not fact.value.is_finite() or fact.unit != 'USDm' or fact.metric not in METRICS:
                    raise ValueError("Unsupported value, unit or metric")
                if fact.id in ids: raise ValueError("Duplicate facts in dataset")
                ids.add(fact.id); self.facts.append(fact)
        self.notes = json.loads(Path(notes_path).read_text()) if Path(notes_path).exists() else []
        self.by_id = {x.id: x for x in self.facts}
    @property
    def tickers(self): return sorted({f.ticker for f in self.facts})
    def history(self, ticker, metric, year, as_of):
        date.fromisoformat(as_of)
        rows = [f for f in self.facts if f.ticker == ticker and f.metric == metric and f.year == year and f.filed <= as_of]
        return sorted(rows, key=lambda f: (f.filed, f.accession))
    def get(self, ticker, metric, year, as_of):
        rows = self.history(ticker, metric, year, as_of)
        if not rows: raise MissingEvidence(f"{ticker} FY{year} {metric} not available in dataset at {as_of}")
        latest = rows[-1]
        if any(x.filed == latest.filed and x.value != latest.value for x in rows):
            raise MissingEvidence(f"Conflicting same-date {metric} values for {ticker} FY{year}")
        return latest
    def lookup_notes(self, ticker, as_of, topics, year=None):
        return [dict(n, id="N-"+hashlib.sha256((n["ticker"]+n["filed"]+n["topic"]).encode()).hexdigest()[:14])
                for n in self.notes if n["ticker"]==ticker and n["filed"]<=as_of and (year is None or n.get('fiscal_year')==year)
                and (not topics or any(v.lower() in n['topic'].lower() for v in topics))]
