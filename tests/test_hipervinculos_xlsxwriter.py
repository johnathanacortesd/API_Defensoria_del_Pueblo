"""Hipervínculos de xlsx estándar (Excel / xlsxwriter).

Excel y xlsxwriter escriben ``<hyperlink ref="H2" r:id="rId1"/>`` y declaran
el prefijo ``r:`` solo en la raíz ``<worksheet>``. El extractor lee solo la
cola de la hoja y parsea el bloque ``<hyperlinks>`` recortado, así que antes
fallaba con «prefijo no ligado»: ``URL Nota`` quedaba como el texto «Link» y
todas las filas de Internet con la misma mención salían como duplicadas.
"""
import io
import logging
import unittest

import xlsxwriter

from pipeline import (
    KEY_MAP,
    _parse_hyperlinks_chunk,
    detectar_duplicados_avanzado,
    expand_menciones,
    extract_hyperlinks_from_xlsx,
    load_dossier_dataframe,
    normalize_dossier_dataframe,
)

URLS = ["https://portal-uno.co/nota-1", "https://portal-dos.co/nota-2"]
MENCION = "Defensoría del Pueblo"


def _dossier_xlsxwriter(urls=URLS):
    bio = io.BytesIO()
    wb = xlsxwriter.Workbook(bio)
    ws = wb.add_worksheet("Hoja1")
    headers = ["ID Noticia", "Fecha", "Hora", "Medio", "Tipo de Medio",
               "Título", "Resumen - Aclaracion", "URL Nota",
               "Empresa rel."]
    ws.write_row(0, 0, headers)
    col_url = headers.index("URL Nota")
    for r, url in enumerate(urls, start=1):
        ws.write_row(r, 0, [r, "2026-12-01", "08:00", f"Portal {r}",
                            "Internet", f"Titular {r}", f"Resumen {r}."])
        ws.write_url(r, col_url, url, string="Link")
        # En Internet (gráfica) la mención sale de «Empresa rel.».
        ws.write(r, col_url + 1, MENCION)
    wb.close()
    return bio.getvalue(), col_url + 1


class TestHipervinculosXlsxwriter(unittest.TestCase):
    def test_extrae_hipervinculos_sin_advertencia(self):
        data, col = _dossier_xlsxwriter()
        logger = logging.getLogger("limpieza_grill")
        with self.assertNoLogs(logger, level="WARNING"):
            links = extract_hyperlinks_from_xlsx(data, "Hoja1")
        self.assertEqual(links, {(2, col): URLS[0], (3, col): URLS[1]})

    def test_load_dossier_conserva_urls(self):
        df = load_dossier_dataframe(_dossier_xlsxwriter()[0])
        urls = [v["url"] for v in df["URL Nota"]]
        self.assertEqual(urls, URLS)

    def test_urls_distintas_misma_mencion_no_son_duplicadas(self):
        df = load_dossier_dataframe(_dossier_xlsxwriter()[0])
        dfn = normalize_dossier_dataframe(df, {}, {})
        rows = detectar_duplicados_avanzado(expand_menciones(dfn), KEY_MAP)
        self.assertEqual([r["Menciones - Empresa"] for r in rows],
                         [MENCION, MENCION])
        self.assertFalse(any(r.get("is_duplicate") for r in rows))

    def test_misma_url_misma_mencion_si_es_duplicada(self):
        # Control: el detector sigue marcando la repetición real.
        df = load_dossier_dataframe(_dossier_xlsxwriter([URLS[0], URLS[0]])[0])
        dfn = normalize_dossier_dataframe(df, {}, {})
        rows = detectar_duplicados_avanzado(expand_menciones(dfn), KEY_MAP)
        self.assertEqual([bool(r.get("is_duplicate")) for r in rows],
                         [False, True])

    def test_bloque_con_prefijos_ya_declarados_o_extra(self):
        ns = b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        ya_declarado = (b'<hyperlinks xmlns:r="' + ns + b'">'
                        b'<hyperlink ref="A1" r:id="rId1"/></hyperlinks>')
        tree = _parse_hyperlinks_chunk(ya_declarado)
        self.assertEqual(tree[0].attrib["{" + ns.decode() + "}id"], "rId1")
        # Excel moderno agrega xr:uid, también declarado solo en la raíz.
        con_xr = (b'<hyperlinks><hyperlink ref="A1" r:id="rId1" '
                  b'xr:uid="{0}"/></hyperlinks>')
        tree = _parse_hyperlinks_chunk(con_xr)
        self.assertEqual(tree[0].attrib["{" + ns.decode() + "}id"], "rId1")


if __name__ == "__main__":
    unittest.main()
