"""v1.36: la hoja de notas ya analizadas se lee solo por la columna ID
(consulta gviz) y en segundo plano mientras se lee el Excel."""
import concurrent.futures
import io

import pandas as pd
import pytest

import pipeline

URL = pipeline.SHEETS_ANALIZADAS_CSV_URL
_READ_CSV = pd.read_csv


def test_letra_columna():
    assert [pipeline._letra_columna(i) for i in (0, 3, 25, 26, 27)] == ["A", "D", "Z", "AA", "AB"]


def test_gviz_pide_solo_la_columna_id(monkeypatch):
    pedidas = []

    def falso_read_csv(u, **kw):
        pedidas.append(u)
        if "limit%200" in u:
            return pd.DataFrame(columns=["FECHA", "TÍTULO", "RESUMEN", "ID", "TEMA"])
        return _READ_CSV(io.StringIO("ID\n\"11,714,750\"\n11714751\n\n"), dtype=str,
                           keep_default_na=False)

    monkeypatch.setattr(pipeline.pd, "read_csv", falso_read_csv)
    ids = pipeline.cargar_ids_analizados_desde_sheets(URL)
    assert ids == {"11714750", "11714751"}
    assert len(pedidas) == 2
    assert "gviz/tq" in pedidas[1] and "select%20D" in pedidas[1]
    assert "export?format=csv" not in "".join(pedidas)


def test_si_gviz_falla_usa_la_exportacion_completa(monkeypatch):
    def falso_read_csv(u, **kw):
        if "gviz" in u:
            raise OSError("sin gviz")
        return pd.DataFrame({"ID": ["1", "2"]})

    monkeypatch.setattr(pipeline.pd, "read_csv", falso_read_csv)
    assert pipeline.cargar_ids_analizados_desde_sheets(URL) == {"1", "2"}


def test_archivo_local_no_usa_gviz(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("ID,TITULO\n5,a\n6,b\n", encoding="utf-8")
    assert pipeline.cargar_ids_analizados_desde_sheets(str(p)) == {"5", "6"}


def test_process_dossier_espera_el_futuro_y_propaga_el_error(monkeypatch):
    fut = concurrent.futures.Future()
    fut.set_exception(pipeline.ErrorSheetsAnalizadas("no se pudo"))
    monkeypatch.setattr(pipeline, "file_to_bytes", lambda f: b"")
    monkeypatch.setattr(pipeline, "load_dossier_dataframe",
                        lambda b, progress=None: pd.DataFrame({"ID Noticia": ["1"]}))
    with pytest.raises(pipeline.ErrorSheetsAnalizadas):
        pipeline.process_dossier(None, {}, {}, ai_config={
            "excluir_analizados": True, "ids_analizados": fut})
