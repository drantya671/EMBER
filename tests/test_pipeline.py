import json
from pathlib import Path
import numpy as np
import pytest
from ember.synthetic import demo_samples
from ember.pipeline import fit, run_evaluation, save_models, load_models, training_arrays
from ember.data import prepare, load_samples, forecast_samples, FEATURE_NAMES
from ember.cli import main


def test_end_to_end_demo_and_model_roundtrip(tmp_path):
    samples = list(demo_samples())
    train = [s for s in samples if s.split == "train"]
    validation = [s for s in samples if s.split == "validation"]
    models = fit(train,max_pixels=10000)
    assert models["training_pixels"] == 10000
    save_models(models,tmp_path / "model")
    restored = load_models(tmp_path / "model")
    metrics = run_evaluation(restored,validation,bootstrap=5,predictions_dir=tmp_path/"maps")
    assert set(metrics) == {"B0","B1","P","T+B1"}
    assert len({m["pixels"] for m in metrics.values()}) == 1
    assert metrics["B1"]["ap"] > metrics["B0"]["ap"]
    assert list((tmp_path/"maps").glob("*.npz"))
    with pytest.raises(ValueError,match="only"):
        fit(validation)
    with pytest.raises(ValueError,match="overlaps"):
        run_evaluation(models,train)
    with pytest.raises(ValueError,match="overwrite"):
        save_models(models,tmp_path/"model")


def test_count_training_has_one_row_per_event_day():
    samples = [s for s in demo_samples() if s.split == "train"]
    _,_,_,rows,_ = training_arrays(samples,1000)
    assert len(rows) == 30  # 6 events * 5 forecast origins, not 120 tiles


def test_real_geotiff_schema_roundtrip(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    raw = tmp_path/"raw"
    for year in (2018,2019,2020):
        folder = raw/str(year)/f"event{year}"
        folder.mkdir(parents=True)
        for day in (1,2,3):
            f = np.zeros((23,5,7),dtype=np.float32)
            f[16] = 10
            f[-1] = np.nan
            f[-1,2,:day] = 0 if day == 1 else 1330
            with rasterio.open(folder/f"{year}-07-0{day}.tif","w",driver="GTiff",height=5,width=7,
                               count=23,dtype="float32",crs="EPSG:32611",
                               transform=from_origin(300000,4000000,375,375)) as ds:
                ds.write(f)
    out = tmp_path/"prepared"
    assert prepare(raw,out,tile_size=4) == 24
    samples = list(load_samples(out,"validation"))
    assert len(samples) == 8
    assert sum(s.y.sum() for s in samples) == 2
    assert {s.fire_id for s in samples} == {"event2020"}
    forecast = list(forecast_samples(raw/'2020'/'event2020',tile_size=4))
    assert {s.day for s in forecast} == {"2020-07-03"}
    assert sum(s.eligible.sum() for s in forecast) == 32
    assert {s.growth_today for s in forecast} == {1}
    assert not any(s.y.any() for s in forecast)
    with pytest.raises(ValueError,match="empty"):
        prepare(raw,out)


def test_cli_demo_outputs_explicit_synthetic_label(tmp_path):
    main(["demo","--out",str(tmp_path)])
    result = json.loads((tmp_path/"metrics.json").read_text())
    assert result["synthetic"] is True
    assert result["split"] == "validation"


def test_final_test_requires_freeze_and_cannot_be_repeated(tmp_path):
    from dataclasses import replace
    samples = list(demo_samples())
    models = fit((s for s in samples if s.split == 'train'),max_pixels=5000)
    folder=tmp_path/'model'
    save_models(models,folder)
    (folder/'validation.json').write_text('{"split":"validation"}')
    main(['freeze','--model',str(folder),'--choice','B1','--reason','test fixture'])
    test_samples = [replace(s,year=2021,day=s.day.replace('2020','2021'),fire_id=s.fire_id.replace('2020','2021'))
                    for s in samples if s.split == 'validation']
    data=tmp_path/'test'
    data.mkdir()
    rows=[]
    for i,s in enumerate(test_samples):
        file=f'{i}.npz'
        np.savez(data/file,x=s.x,y=s.y,eligible=s.eligible,distance=s.distance,today=s.today)
        rows.append(dict(file=file,fire_id=s.fire_id,year=s.year,day=s.day,tile=s.tile,
                         growth_today=s.growth_today,growth_next=s.growth_next))
    (data/'manifest.json').write_text(json.dumps(dict(schema=1,features=FEATURE_NAMES,samples=rows)))
    args=['evaluate','--data',str(data),'--model',str(folder),'--out',str(tmp_path/'results'),'--test-once','--bootstrap','0']
    with pytest.raises(SystemExit):
        main(args)
    assert not (folder/'test-used.json').exists()
    args += ['--freeze',str(folder/'frozen.json')]
    main(args)
    assert (folder/'test-used.json').exists()
    with pytest.raises(FileExistsError):
        main(args)
