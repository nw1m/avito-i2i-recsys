import argparse
from pathlib import Path
import duckdb

def check(data, output):
    con=duckdb.connect()
    con.execute("set threads=6; set memory_limit='4GB'")
    cat=f"read_parquet('{data}/catalog.parquet')"
    h=f"read_parquet('{data}/history.parquet')"
    for suffix in ('','_extra'):
        req=f"read_parquet('{data}/requests{suffix}.parquet')"
        answer=f"read_csv('{output}/answer{suffix}.csv',header=true,all_varchar=true)"
        n,unique=con.execute(f"select count(*),count(distinct request_id) from {answer}").fetchone()
        expected=con.execute(f"select count(*) from {req}").fetchone()[0]
        assert n==unique==expected,(suffix,n,unique,expected)
        assert not con.execute(f"select count(*) from {answer} a anti join {req} r using(request_id)").fetchone()[0]
        assert not con.execute(f"""select count(*) from {answer}
           where len(string_split(coalesce(item_ids,''),' '))>10
           or (item_ids is not null and len(list_distinct(string_split(item_ids,' '))) <> len(string_split(item_ids,' ')))""").fetchone()[0]
        con.execute(f"""create or replace temp table rec as
          select r.user_id,r.anchor_item_id,try_cast(unnest(string_split(a.item_ids,' ')) as integer) as item_id
          from {answer} a join {req} r using(request_id) where a.item_ids is not null and a.item_ids<>''""")
        bad=con.execute(f"""select count(*) from rec r
          left join {cat} a on r.anchor_item_id=a.item_id
          left join {cat} b on r.item_id=b.item_id
          where b.item_id is null or a.item_id is null or r.item_id=r.anchor_item_id
             or a.microcat_id<>b.microcat_id or a.region_id<>b.region_id""").fetchone()[0]
        assert bad==0,(suffix,'invalid items',bad)
        blocked=con.execute(f"""select count(*) from rec r semi join
           (select user_id,item_id from {h} where event_type='first_text_message') h
           using(user_id,item_id)""").fetchone()[0]
        assert blocked==0,(suffix,'already contacted',blocked)
        lengths=con.execute(f"""select min(case when coalesce(item_ids,'')='' then 0 else len(string_split(item_ids,' ')) end),
        avg(case when coalesce(item_ids,'')='' then 0 else len(string_split(item_ids,' ')) end),
        max(case when coalesce(item_ids,'')='' then 0 else len(string_split(item_ids,' ')) end) from {answer}""").fetchone()
        print(f'answer{suffix}.csv: {n} requests; min/avg/max candidates {lengths}; rules OK')
    assert (output/'answer.csv').stat().st_size <= 5_000_000
    print('File size OK')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('.'))
    args=p.parse_args()
    check(args.data,args.output)
