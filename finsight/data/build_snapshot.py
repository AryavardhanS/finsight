"""Rebuild the curated numerical snapshot; all amounts in USD millions.

No scraped narrative is redistributed. Each numerical fact carries a filing URL.
The figures are historical, not current market data.
"""
import csv
from pathlib import Path

FIELDS = ('revenue', 'operating_expenses', 'operating_income', 'net_income', 'operating_cash_flow', 'capex')
BALANCE = ('assets','liabilities','equity','current_assets','current_liabilities','cash','receivables')
FILINGS = [
    ('GOOGL', 'Alphabet Inc.', '1652044', '0001652044-25-000014', '2025-02-05', 'goog-20241231.htm', {
        2022: (282836,207994,74842,59972,91495,31485),
        2023: (307394,223101,84293,73795,101746,32251),
        2024: (350018,237628,112390,100118,125299,52535),
    }, {
        2023: (402392,119013,283379,171530,81814,24048,47964),
        2024: (450256,125172,325084,163711,89122,23466,52340),
    }),
    ('AMZN', 'Amazon.com, Inc.', '1018724', '0001018724-25-000004', '2025-02-07', 'amzn-20241231.htm', {
        2022: (513983,501735,12248,-2722,46752,63645),
        2023: (574785,537933,36852,30425,84946,52729),
        2024: (637959,569366,68593,59248,115877,82999),
    }, {
        2023: (527854,325979,201875,172351,164917,73387,52253),
        2024: (624894,338924,285970,190867,179431,78779,55451),
    }),
    ('META', 'Meta Platforms, Inc.', '1326801', '0001326801-25-000017', '2025-01-30', 'meta-20241231.htm', {
        2022: (116609,87665,28944,23200,50475,31186),
        2023: (134902,88151,46751,39098,71113,27045),
        2024: (164501,95121,69380,62360,91328,37256),
    }, {
        2023: (229623,76455,153168,85365,31960,41862,16169),
        2024: (276054,93417,182637,100045,33596,43889,16994),
    }),
    ('GOOGL', 'Alphabet Inc.', '1652044', '0001652044-24-000022', '2024-01-31', 'goog-20231231.htm', {
        2021: (257637,178923,78714,76033,91652,24640),
        2022: (282836,207994,74842,59972,91495,31485),
        2023: (307394,223101,84293,73795,101746,32251),
    }, {}),
]

def build():
    rows = []
    for ticker, company, cik, accession, filed, document, income, balance in FILINGS:
        url = f'https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace("-", "")}/{document}'
        for series, fields in ((income, FIELDS), (balance, BALANCE)):
            for year, vals in series.items():
                for metric, value in zip(fields, vals, strict=True):
                    section = ('Consolidated balance sheets' if metric in BALANCE else
                               'Consolidated statements of cash flows' if metric in ('operating_cash_flow','capex') else
                               'Consolidated statements of income/operations')
                    note = ('Sum of current and separately listed non-current liabilities' if ticker == 'AMZN' and metric == 'liabilities' else
                            'Accounts receivable, net and other; broader than trade receivables' if ticker == 'AMZN' and metric == 'receivables' else
                            'Gross cash purchases of property and equipment, positive outflow; excludes lease principal and sale proceeds' if metric == 'capex' else '')
                    rows.append(dict(ticker=ticker, company=company, metric=metric, year=year,
                                     value=value, unit='USDm', filed=filed, accession=accession,
                                     source=url, section=section, note=note))
    p = Path(__file__).with_name('facts.csv')
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} facts written to {p}')

if __name__ == '__main__': build()
