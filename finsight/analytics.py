"""Evidence-linked multiyear forecasts, illustrative DCF and filing consistency checks."""
from decimal import Decimal
from .engine import add, sub, mul, div, constant, evaluate, rounded
from .store import MissingEvidence

def sum_expr(items):
    if not items:return constant(0)
    if len(items)==1:return items[0]
    middle=len(items)//2
    return add(sum_expr(items[:middle]),sum_expr(items[middle:]))

def compound(pct,year):
    v=Decimal(str(pct))/100+1
    return constant(v**year)

def forecast(engine,t,y,years=5,revenue_growth=8,expense_growth=6,tax=25,capex_growth=5,da_pct=60,wc_pct=10,wacc=10,terminal_growth=3,valuation=False):
    if not 1<=years<=5:raise ValueError('Forecast horizon must be 1–5 years')
    pars=[revenue_growth,expense_growth,tax,capex_growth,da_pct,wc_pct,wacc,terminal_growth]
    if not all(Decimal(str(x)).is_finite() for x in pars):raise ValueError('Nonfinite forecast assumption')
    if not (-100<revenue_growth<=100 and -100<expense_growth<=100 and -100<capex_growth<=100 and 0<=tax<=100 and 0<=da_pct<=200 and 0<=wc_pct<=100 and 0<wacc<=100 and -20<=terminal_growth<wacc):
        raise ValueError('Invalid forecast assumptions; WACC must exceed terminal growth')
    f=lambda m:engine.f(t,m,y)
    base_rev,base_oi,base_net,base_capex,base_cash,base_assets,liabilities,equity=[f(m) for m in ('revenue','operating_income','net_income','capex','cash','assets','liabilities','equity')]
    try: base_exp=f('operating_expenses')
    except MissingEvidence: base_exp=sub(base_rev,base_oi)
    try: temporary=f('temporary_equity')
    except MissingEvidence: temporary=constant(0)
    after_tax=constant(1-Decimal(str(tax))/100)
    da_ratio=constant(Decimal(str(da_pct))/100);wc_ratio=constant(Decimal(str(wc_pct))/100)
    cashflows=[];noncash=[];net_income=[];fcff=[];claims=[];checks={}
    initial_residual=sub(base_assets,add(add(liabilities,equity),temporary))
    claims.append(engine.claim('opening_balance_residual','USDm',initial_residual))
    checks['opening_balance_residual']=abs(Decimal(claims[-1]['value']))<=1
    for n in range(1,years+1):
        rev=mul(base_rev,compound(revenue_growth,n));prev_rev=mul(base_rev,compound(revenue_growth,n-1))
        exp=mul(base_exp,compound(expense_growth,n));oi=sub(rev,exp)
        ni=add(base_net,mul(sub(oi,base_oi),after_tax))
        capex=mul(base_capex,compound(capex_growth,n));da=mul(capex,da_ratio);wc=mul(sub(rev,prev_rev),wc_ratio)
        ocf=sub(add(ni,da),wc);cash_delta=sub(ocf,capex);net_income.append(ni)
        prior_cash=add(base_cash,sum_expr(cashflows));cashflows.append(cash_delta)
        closing_cash=add(base_cash,sum_expr(cashflows));noncash.append(add(sub(capex,da),wc))
        closing_assets=add(closing_cash,add(sub(base_assets,base_cash),sum_expr(noncash)))
        closing_equity=add(equity,sum_expr(net_income));bal=sub(closing_assets,add(add(liabilities,closing_equity),temporary))
        cf_res=sub(closing_cash,add(prior_cash,cash_delta))
        free=sub(sub(add(mul(oi,after_tax),da),capex),wc);fcff.append(free)
        fields={'revenue':rev,'operating_income':oi,'net_income':ni,'capex':capex,'depreciation':da,'working_capital_increase':wc,
                'operating_cash_flow':ocf,'investing_cash_flow':mul(capex,constant(-1)),'closing_cash':closing_cash,'assets':closing_assets,
                'liabilities':liabilities,'equity':closing_equity,'balance_residual':bal,'cash_rollforward_residual':cf_res,'unlevered_fcf':free}
        for name,expr in fields.items():
            label=f'FY{y+n}_{name}';c=engine.claim(label,'USDm',expr);claims.append(c)
            if name.endswith('residual'):checks[label]=abs(Decimal(c['value']))<=1
    if valuation:
        discount=lambda i:compound(wacc,i)
        discounted=[div(v,discount(i)) for i,v in enumerate(fcff,1)]
        terminal=div(mul(fcff[-1],compound(terminal_growth,1)),constant((Decimal(str(wacc))-Decimal(str(terminal_growth)))/100))
        pv_terminal=div(terminal,discount(years))
        claims.extend([engine.claim('pv_forecast_unlevered_fcf','USDm',sum_expr(discounted)),
                       engine.claim('terminal_enterprise_value','USDm',terminal),
                       engine.claim('pv_terminal_value','USDm',pv_terminal),
                       engine.claim('illustrative_enterprise_value','USDm',add(sum_expr(discounted),pv_terminal))])
    flags=[]
    if not all(checks.values()):flags.append('Opening or projected accounting identity fails; do not rely on this scenario.')
    if any(Decimal(c['value'])<0 for c in claims if c['label'].endswith('_closing_cash')):flags.append('Illustrative financing shortfall under fixed financing assumptions.')
    return {'ticker':t,'year':y,'claims':claims,'checks':checks,'flags':flags,'gaps':[],
            'assumptions':{'years':years,'revenue_growth_pct':revenue_growth,'operating_expenses_growth_pct':expense_growth,'tax_pct':tax,'capex_growth_pct':capex_growth,'depreciation_pct_of_capex':da_pct,'incremental_working_capital_pct':wc_pct,'wacc_pct':wacc,'terminal_growth_pct':terminal_growth,'financing':0,'dividends':0,'liabilities_fixed':True},
            'caveat':'Illustrative constant-growth, aggregate linked statements; historical operating and net income bridge held fixed. DCF values enterprise, not equity or share price. No market inputs, debt bridge or recommendation. Negative terminal cash flows can make the perpetuity unreliable.'}

def filing_audit(engine,t,y):
    """Flag inconsistent dated observations with identical normalized metric/period/unit."""
    r=engine.revisions(t,y)
    r['tool']='audit';r['flags']=[]
    for ch in r['changes']:
        before=Decimal(ch['previous']['value']);after=Decimal(ch['later']['value'])
        pct=abs(after-before)/abs(before)*100 if before else None
        ch['classification']='same_date_conflict' if ch['previous']['filed']==ch['later']['filed'] else 'cross_filing_revision_candidate'
        ch['absolute_change_pct']=str(pct.quantize(Decimal('0.01'))) if pct is not None else None
        if pct is not None and pct>=5:r['flags'].append(f"{ch['metric']}: normalized value changed by at least 5%; inspect original filings.")
        if ch['classification']=='same_date_conflict':r['flags'].append(f"{ch['metric']}: same-date incompatible observations; point-in-time lookup abstains.")
    r['caveat']='Normalized numeric comparison only; changed values can reflect restatement, reclassification or tag differences, and do not establish misconduct. Narrative contradiction detection is not claimed.'
    return r
