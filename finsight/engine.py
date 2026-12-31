"""Typed, deterministic financial calculations. Monetary values are USD millions."""
from decimal import Decimal, ROUND_HALF_UP
from .store import MissingEvidence

def leaf(fact): return {"fact": fact.id}
def constant(value): return {"assumption": str(value)}
def op(kind, a, b): return {"op":kind,"args":[a,b]}
def add(a,b): return op("add",a,b)
def sub(a,b): return op("sub",a,b)
def mul(a,b): return op("mul",a,b)
def div(a,b): return op("div",a,b)
def ratio(a,b): return mul(div(a,b),constant(100))
def growth(a,b): return ratio(sub(a,b),b)

def evaluate(expr, store, cutoff, depth=0):
    if depth>30: raise ValueError("Expression too deep")
    if set(expr)=={"fact"}:
        f = store.by_id[expr['fact']]
        if f.filed>cutoff: raise ValueError("Look-ahead evidence")
        if store.get(f.ticker,f.metric,f.year,cutoff).id != f.id:
            raise ValueError("Stale fact used in calculation")
        return f.value, {f.id}
    if set(expr)=={"assumption"}:
        x=Decimal(expr['assumption'])
        if not x.is_finite(): raise ValueError("Nonfinite assumption")
        return x,set()
    if set(expr)!={"op","args"} or len(expr['args'])!=2: raise ValueError("Invalid expression")
    a,sa=evaluate(expr['args'][0],store,cutoff,depth+1)
    b,sb=evaluate(expr['args'][1],store,cutoff,depth+1)
    k=expr['op']
    if k=="add": v=a+b
    elif k=="sub": v=a-b
    elif k=="mul": v=a*b
    elif k=="div":
        if b==0: raise MissingEvidence("Zero denominator")
        v=a/b
    else: raise ValueError("Unknown operation")
    return v,sa|sb

def rounded(v): return str(v.quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))

class Engine:
    def __init__(self,store,cutoff): self.store=store; self.cutoff=cutoff
    def f(self,t,m,y): return leaf(self.store.get(t,m,y,self.cutoff))
    def claim(self,label,unit,expr):
        v,ids=evaluate(expr,self.store,self.cutoff)
        return dict(label=label,unit=unit,value=rounded(v),formula=expr,evidence=sorted(ids))
    def metric(self,t,y,name):
        f=lambda m,year=y:self.f(t,m,year)
        if name in ('revenue','operating_income','net_income','operating_cash_flow','capex','assets','liabilities','equity','cash','receivables','current_assets','current_liabilities','operating_expenses'):
            return self.claim(name,'USDm',f(name))
        if name in ('revenue_growth','net_income_growth','ocf_growth','capex_growth','receivables_growth'):
            m={'revenue_growth':'revenue','net_income_growth':'net_income','ocf_growth':'operating_cash_flow','capex_growth':'capex','receivables_growth':'receivables'}[name]
            prev=self.store.get(t,m,y-1,self.cutoff)
            if prev.value<=0: raise MissingEvidence("Growth percentage undefined for nonpositive prior base")
            return self.claim(name,'%',growth(f(m),f(m,y-1)))
        if name=='operating_margin': e=ratio(f('operating_income'),f('revenue')); u='%'
        elif name=='net_margin': e=ratio(f('net_income'),f('revenue')); u='%'
        elif name=='cash_conversion':
            if self.store.get(t,'net_income',y,self.cutoff).value<=0: raise MissingEvidence("Cash conversion undefined for nonpositive earnings")
            e=div(f('operating_cash_flow'),f('net_income')); u='x'
        elif name=='fcf': e=sub(f('operating_cash_flow'),f('capex')); u='USDm'
        elif name=='fcf_margin': e=ratio(sub(f('operating_cash_flow'),f('capex')),f('revenue')); u='%'
        elif name=='current_ratio': e=div(f('current_assets'),f('current_liabilities')); u='x'
        elif name=='liabilities_to_assets': e=ratio(f('liabilities'),f('assets')); u='%'
        elif name=='accrual_gap': e=sub(f('net_income'),f('operating_cash_flow')); u='USDm'
        elif name=='balance_residual':
            try: temp=f('temporary_equity')
            except MissingEvidence: temp=constant(0)
            e=sub(f('assets'),add(add(f('liabilities'),f('equity')),temp)); u='USDm'
        elif name=='income_residual': e=sub(f('revenue'),add(f('operating_expenses'),f('operating_income'))); u='USDm'
        else: raise ValueError("Unsupported metric")
        return self.claim(name,u,e)
    def metrics(self,t,y,names):
        claims=[]; gaps=[]
        for n in names:
            try: claims.append(self.metric(t,y,n))
            except MissingEvidence as e: gaps.append(f"{n}: {e}")
        return {"ticker":t,"year":y,"claims":claims,"gaps":gaps}
    def profile(self,t,y):
        return self.metrics(t,y,('revenue','operating_income','net_income','operating_cash_flow','capex','fcf','operating_margin','net_margin','current_ratio','liabilities_to_assets','revenue_growth'))
    def earnings(self,t,y):
        response=self.metrics(t,y,('net_income','operating_cash_flow','net_income_growth','ocf_growth','cash_conversion','accrual_gap','fcf','capex_growth','receivables_growth','revenue_growth'))
        vals={x['label']:Decimal(x['value']) for x in response['claims']}
        flags=[]; topics=[]
        if 'net_income_growth' in vals and 'ocf_growth' in vals and vals['net_income_growth']-vals['ocf_growth']>10:
            flags.append("Earnings growth outpaced operating cash flow growth by over 10 percentage points; investigate timing and non-cash effects.")
            topics+=['operating cash flow','operating expenses']
        if vals.get('accrual_gap',0)>0:
            flags.append("Net income exceeds operating cash flow; investigate working capital and non-cash items.")
            topics+=['operating cash flow']
        if vals.get('capex_growth',0)>25:
            flags.append("Gross cash capital expenditure increased by over 25%; investigate capital investment and cash-flow definitions.")
            topics+=['capital spending']
        if 'receivables_growth' in vals and 'revenue_growth' in vals and vals['receivables_growth']-vals['revenue_growth']>10:
            flags.append("Reported receivables grew faster than revenue by over 10 percentage points; check reporting definitions and collections.")
            topics+=['operating cash flow']
        response.update(flags=flags,topics=sorted(set(topics)),caveat="Rules are screening heuristics, not evidence of misconduct. FCF uses gross cash PP&E purchases, excludes lease principal; differs from company-specific measures.")
        return response
    def reconcile(self,t,y):
        result=self.metrics(t,y,('income_residual','balance_residual','fcf'))
        result['checks']={x['label']:abs(Decimal(x['value']))<=Decimal('1.00') for x in result['claims'] if x['label'].endswith('residual')}
        result['caveat']="Balance and income identity checks use independently reported totals; FCF is derived, not a full cash-flow reconciliation."
        return result
    def revisions(self,t,y):
        changes=[]; comparable=0; unavailable=[]
        for m in ('revenue','operating_income','net_income','operating_cash_flow','capex','assets','equity'):
            rows=self.store.history(t,m,y,self.cutoff)
            if len(rows)<2: unavailable.append(m); continue
            comparable+=1
            for a,b in zip(rows,rows[1:]):
                if a.value!=b.value: changes.append({"metric":m,"previous":a.public(),"later":b.public(),"difference":str(b.value-a.value)})
        return {"ticker":t,"year":y,"comparable_metrics":comparable,"changes":changes,"unavailable":unavailable,
                "caveat":"A changed value is a revision candidate, not proof of a formal restatement. Review filing disclosures. No comparable versions means insufficient evidence."}
    def scenario(self,t,y,revenue_change,expense_change,tax_rate):
        # Explicit hypothetical shocks; keep baseline non-operating income, financing,
        # tax adjustment and noncash/working-capital bridge outside this simplified model.
        rev=self.f(t,'revenue',y); exp=self.f(t,'operating_expenses',y)
        oi=self.f(t,'operating_income',y); ni=self.f(t,'net_income',y)
        cash=self.f(t,'operating_cash_flow',y); capex=self.f(t,'capex',y)
        newrev=mul(rev,add(constant(1),div(constant(revenue_change),constant(100))))
        newexp=mul(exp,add(constant(1),div(constant(expense_change),constant(100))))
        newoi=sub(newrev,newexp)
        delta=mul(sub(newoi,oi),sub(constant(1),div(constant(tax_rate),constant(100))))
        newni=add(ni,delta); newcash=add(cash,delta)
        claims=[self.claim(n,'USDm',e) for n,e in [('scenario_revenue',newrev),('scenario_operating_expenses',newexp),('scenario_operating_income',newoi),('scenario_net_income',newni),('scenario_operating_cash_flow',newcash),('scenario_fcf',sub(newcash,capex))]]
        return {"ticker":t,"year":y,"claims":claims,"gaps":[],"assumptions":{"revenue_change_pct":revenue_change,"expense_change_pct":expense_change,"marginal_tax_pct":tax_rate},
                "caveat":"Illustrative sensitivity, not a forecast or full three-statement model. Holds capex, non-operating items and working-capital/noncash bridge constant; uses marginal tax on incremental operating profit."}

    def model(self,t,y,revenue_change,expense_change,tax_rate,capex_change=0,da_pct=60,wc_pct=10):
        """Linked one-period aggregate three-statement sensitivity.
        Opening balance sheet uses the reported year end; all forward values are estimates.
        """
        f=lambda m:self.f(t,m,y)
        rev=mul(f('revenue'),add(constant(1),div(constant(revenue_change),constant(100))))
        try: base_exp=f('operating_expenses'); expense_source='reported costs and expenses'
        except MissingEvidence: base_exp=sub(f('revenue'),f('operating_income')); expense_source='derived from reported revenue less operating income'
        exp=mul(base_exp,add(constant(1),div(constant(expense_change),constant(100))))
        oi=sub(rev,exp)
        delta=mul(sub(oi,f('operating_income')),sub(constant(1),div(constant(tax_rate),constant(100))))
        ni=add(f('net_income'),delta)
        capex=mul(f('capex'),add(constant(1),div(constant(capex_change),constant(100))))
        da=mul(capex,div(constant(da_pct),constant(100)))
        wc=mul(sub(rev,f('revenue')),div(constant(wc_pct),constant(100)))
        ocf=sub(add(ni,da),wc)
        icf=mul(capex,constant(-1))
        financing=constant(0)
        cash_change=add(add(ocf,icf),financing)
        closing_cash=add(f('cash'),cash_change)
        opening_noncash=sub(f('assets'),f('cash'))
        closing_noncash=add(sub(add(opening_noncash,capex),da),wc)
        assets=add(closing_cash,closing_noncash)
        liabilities=f('liabilities')
        equity=add(f('equity'),ni)
        try: temp=f('temporary_equity'); temporary_reported=True
        except MissingEvidence: temp=constant(0); temporary_reported=False
        balance_check=sub(assets,add(add(liabilities,equity),temp))
        opening_check=sub(f('assets'),add(add(f('liabilities'),f('equity')),temp))
        cf_check=sub(closing_cash,add(f('cash'),cash_change))
        claims=[self.claim(n,'USDm',e) for n,e in [
            ('projected_revenue',rev),('projected_operating_expenses',exp),('projected_operating_income',oi),
            ('projected_net_income',ni),('projected_depreciation',da),('projected_working_capital_increase',wc),
            ('projected_operating_cash_flow',ocf),('projected_investing_cash_flow',icf),
            ('projected_cash_change',cash_change),('opening_cash',f('cash')),('projected_closing_cash',closing_cash),
            ('projected_noncash_assets',closing_noncash),('projected_assets',assets),('projected_liabilities',liabilities),
            ('projected_equity',equity),('opening_balance_residual',opening_check),
            ('projected_balance_residual',balance_check),('projected_cash_rollforward_residual',cf_check)]]
        if temporary_reported: claims.append(self.claim('projected_temporary_equity','USDm',temp))
        V={c['label']:Decimal(c['value']) for c in claims}
        flags=[]
        if V['projected_closing_cash']<0:flags.append("Illustrative funding gap: negative modeled cash before financing.")
        checks={key:abs(V[key])<=Decimal('1.00') for key in ('opening_balance_residual','projected_balance_residual','projected_cash_rollforward_residual')}
        if not all(checks.values()):flags.append("Balance reconciliation failed; inspect opening facts.")
        return {"ticker":t,"year":y,"claims":claims,"gaps":[],"checks":checks,"flags":flags,
                "assumptions":{"projection_year":y+1,"base_expense_source":expense_source,"revenue_change_pct":revenue_change,"operating_expense_change_pct":expense_change,
                "marginal_tax_pct":tax_rate,"capex_change_pct":capex_change,"depreciation_pct_of_capex":da_pct,
                "working_capital_pct_of_incremental_revenue":wc_pct,"financing_cash_flow":0,"dividends":0,"liabilities_change":0,"temporary_equity_change":0,"temporary_equity_if_not_reported":"assumed zero; residual check detects imbalance"},
                "caveat":"Illustrative linked aggregate model, not a forecast or detailed accounting budget. Fixed non-operating/after-tax bridge, no financing/dividends; D&A and incremental working capital are assumptions, not company guidance. No market or investment recommendation."}

def verify_report(results,store,cutoff):
    """Re-evaluate all numerical expression trees and validate exact evidence lineage."""
    count=0; failures=[]
    for r in results:
        for c in r.get('claims',[]):
            try:
                v,ids=evaluate(c['formula'],store,cutoff)
                if rounded(v)!=c['value'] or sorted(ids)!=c['evidence']: raise ValueError("Value or evidence mismatch")
                if not ids: raise ValueError("No filing evidence")
                count+=1
            except (ValueError,KeyError,ArithmeticError,TypeError) as e: failures.append(c.get('label','unknown')+': '+str(e))
        for ch in r.get('changes',[]):
            try:
                a,b=(store.by_id[ch[k]['id']] for k in ('previous','later'))
                if (a.public()!=ch['previous'] or b.public()!=ch['later'] or a.filed>b.filed or b.filed>cutoff
                    or (a.ticker,a.metric,a.year)!=(b.ticker,b.metric,b.year) or str(b.value-a.value)!=ch['difference']):
                    raise ValueError('Invalid revision evidence')
                if r.get('tool')=='audit':
                    pct=abs(b.value-a.value)/abs(a.value)*100 if a.value else None
                    expected=str(pct.quantize(Decimal('0.01'))) if pct is not None else None
                    classification='same_date_conflict' if a.filed==b.filed else 'cross_filing_revision_candidate'
                    if ch.get('absolute_change_pct')!=expected or ch.get('classification')!=classification:raise ValueError('Invalid filing audit classification')
                count+=1
            except (ValueError,KeyError,TypeError) as e: failures.append(str(e))
    return {"passed":not failures,"verified_claims":count,"failures":failures}
