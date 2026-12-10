import argparse
from pathlib import Path
import duckdb
import numpy as np

def export(con, query, path, dtype):
    with open(path, 'wb') as f:
        reader = con.execute(query).to_arrow_reader(250_000)
        for b in reader:
            arr = np.empty(b.num_rows, dtype=dtype)
            for i, name in enumerate(arr.dtype.names):
                arr[name] = b.column(i).to_numpy(zero_copy_only=False)
            arr.tofile(f)

def prepare(data, work):
    work.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set threads=8; set memory_limit='5GB'")
    con.execute(f"SET temp_directory='{work}/tmp'")
    cat = f"read_parquet('{data}/catalog.parquet')"
    h = f"read_parquet('{data}/history.parquet')"
    req = f"read_parquet('{data}/requests_extra.parquet')"
    # Индекс каталога используется вместо больших исходных id.
    con.execute(f"""CREATE TABLE catalog AS SELECT item_id, microcat_id, location_id, region_id,
     (row_number() over(order by item_id)-1)::INTEGER AS idx,
     dense_rank() over(order by microcat_id, region_id)::INTEGER AS grp FROM {cat}""")
    export(con, 'select item_id, grp, location_id from catalog order by idx', work/'items.bin',
           [('id','<i4'),('group','<i4'),('loc','<i4')])
    # Все события сохраняем в порядке пользователя, группы и времени.
    export(con, f"""SELECT h.user_id, c.idx, (h.event_time_offset_us//1000000)::INTEGER,
      CASE h.event_type WHEN 'first_text_message' THEN 2 WHEN 'favorite' THEN 1 ELSE 0 END::INTEGER
      FROM {h} h INNER JOIN catalog c USING(item_id)
      ORDER BY h.user_id, c.grp, h.event_time_offset_us, c.idx, h.event_type""",
      work/'events.bin',[('u','<i4'),('i','<i4'),('t','<i4'),('e','<i4')])
    export(con,f"select user_id, idx, (anchor_view_offset_us//1000000)::INTEGER from {req} join catalog on anchor_item_id=item_id order by request_id",
           work/'requests.bin',[('u','<i4'),('i','<i4'),('t','<i4')])
    con.execute(f"copy (select request_id from {req} order by request_id) to '{work}/request_ids.csv' (header true)")

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    prepare(a.data,a.work)
