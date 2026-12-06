# -*- coding: utf-8 -*-
"""v1.40: «texto» sale de las menciones del cliente en el «Resumen -
Aclaracion», y las dos columnas intercambian su lugar en el boletín.
Casos reales del dossier del 2026-12-05 (4 p.m.), citados por ID Noticia."""
import pipeline as P

B = "Defensoría del Pueblo"
AL = ["Defensoría", "la Defensoría", "Defensoría del Pueblo", "Defensoría del Pueblo de Colombia",
      "defensoría delegada", "defensor regional", "DP"]
VO = ["Iris Marín Ortiz", "Iris Marín"]
RELLENO = "Las autoridades revisan la situación en el municipio y anunciaron más controles. " * 8


def _t(res, tit=""):
    return P.texto_menciones(res, tit, B, AL, VO)


def test_orden_columnas_intercambiado():
    cols = P.columnas_boletin(False)
    assert cols.index("Resumen - Aclaracion") == cols.index("Link Nota") + 1
    assert cols.index("texto") == cols.index("Contexto analizado") + 1
    assert "TIPO" not in cols and "GÉNERO" not in cols


def test_solo_oraciones_con_mencion_unidas_con_separador():
    res = (RELLENO + "La Defensoría del Pueblo emitió la Alerta Temprana 032 de 2026. " + RELLENO
           + "La defensora Iris Marín pidió acciones urgentes. " + RELLENO)
    t = _t(res)
    assert t == ("La Defensoría del Pueblo emitió la Alerta Temprana 032 de 2026. […] "
                 "La defensora Iris Marín pidió acciones urgentes.")


def test_resumen_corto_va_completo():
    res = "Secretaría de la Mujer. Defensoría del Pueblo. El caso sigue."
    assert _t(res) == res


def test_defensores_de_algo_no_es_la_marca_y_dp_solo_aislada():
    res = (RELLENO + "Petro habló de un puñado de defensores del narcotráfico. " + RELLENO
           + "Los defensores ambientales del Atrato denunciaron amenazas. " + RELLENO)
    assert _t(res) == ""  # sin mención: la app usa el cálculo anterior
    busca = P.patron_menciones(B, AL, VO)
    assert busca("Según la DP, hubo 20 casos.")
    assert not busca("se abrió el dp. y el caso")


def test_oracion_vecina_que_se_refiere_a_la_entidad():
    # 62363839: «La entidad señaló…» va antes de «Además, la Defensoría…».
    res = (RELLENO + "La entidad señaló que su acompañamiento busca proteger el derecho a la salud. "
           "Además, la Defensoría destacó que la conciliación debe ir con el pago oportuno. " + RELLENO)
    t = _t(res)
    assert t.startswith("La entidad señaló")
    assert "Además, la Defensoría destacó" in t


def test_relleno_de_la_pagina_no_entra():
    # 62365464: «Asimismo, la institución…» no arrastra el «Le puede interesar».
    res = (RELLENO + "Le pued einteresar: Disidencias atacaron al Ejército en Suárez. "
           "Asimismo, la institución indicó que la intervención respondió a las alertas tempranas "
           "023 de 2024 y 001 de 2025 de la Defensoría del Pueblo. " + RELLENO)
    t = _t(res)
    assert t.startswith("Asimismo, la institución")
    assert "interesar" not in t


def test_credito_y_lista_de_fuentes_fuera_si_hay_otra_mencion():
    # 62372331: lista de fuentes al final.
    res = (RELLENO + "Según la Defensoría del Pueblo, el Estado Mayor Central de las disidencias fue responsable del 47,1 % de los casos de reclutamiento registrados en 2025 en el país. "
           + RELLENO + "Fuentes: Comisión de la Verdad · Defensoría del Pueblo, vía El Espectador · UNODC. "
           "Foto: Defensoría.")
    assert _t(res) == ("Según la Defensoría del Pueblo, el Estado Mayor Central de las disidencias fue responsable "
                      "del 47,1 % de los casos de reclutamiento registrados en 2025 en el país.")


def test_maximo_unos_1500_caracteres():
    o = "La Defensoría del Pueblo advirtió riesgos para las comunidades campesinas de la región. "
    t = _t(RELLENO + (o.replace("región", "región %d") + RELLENO) * 40 % tuple(range(40)))
    assert len(t) <= P.TEXTO_MAX_CARACTERES


def test_sin_tildes_ni_mayusculas():
    o = "La DEFENSORIA DEL PUEBLO rechazó el ataque contra la caravana humanitaria y pidió garantías inmediatas para las comunidades campesinas e indígenas de la zona rural del municipio."
    assert _t(RELLENO + o + " " + RELLENO) == o


def test_app_de_punta_a_punta_texto_desde_el_resumen():
    import io
    from openpyxl import Workbook, load_workbook
    from test_v134_solo_limpieza import _perfil, _sin_api
    relleno = "Las autoridades del municipio anunciaron controles en las vías rurales. " * 6
    cuerpo = (relleno + "La Defensoría del Pueblo emitió la Alerta Temprana 032 de 2026 para Santa Rosa. "
              "La entidad formuló 17 recomendaciones a las autoridades. " + relleno)
    wb = Workbook()
    ws = wb.active
    ws.append(["NoticiaId", "Fecha", "Medio", "Tipo de Medio", "Título", "CuerpoEs",
               "URL Nota", "Menciones - Empresa", "Empresa rel."])
    ws.append([201, "2026-12-05", "Caracol", "Internet", "Alerta en Santa Rosa", cuerpo,
               "https://ejemplo.co/sr", B, B])
    bio = io.BytesIO()
    wb.save(bio)
    ps = _sin_api()
    for p in ps:
        p.start()
    try:
        res = P.process_dossier(io.BytesIO(bio.getvalue()), {}, {}, ai_config=_perfil())
    finally:
        for p in ps:
            p.stop()
    filas = list(load_workbook(io.BytesIO(res["output_data"])).active.iter_rows(values_only=True))
    fila = dict(zip(filas[0], filas[1]))
    assert fila["texto"] == ("La Defensoría del Pueblo emitió la Alerta Temprana 032 de 2026 para Santa Rosa. […] "
                             "La entidad formuló 17 recomendaciones a las autoridades.")
    assert filas[0].index("Resumen - Aclaracion") == filas[0].index("Link Nota") + 1


def test_v141_mencion_unica_corta_suma_la_anterior():
    # 12040141 (Telemedellín): la mención sola no dice dónde.
    res = (RELLENO + "Más de 500 personas salieron desplazadas de sus viviendas en Yarumal. "
           "La Alcaldía y la Defensoría del Pueblo atienden a las familias. " + RELLENO)
    assert _t(res) == ("Más de 500 personas salieron desplazadas de sus viviendas en Yarumal. […] "
                       "La Alcaldía y la Defensoría del Pueblo atienden a las familias.")


def test_v141_la_institucion_no_entra_como_vecina():
    # 62395053: «La institución…» era el Ejército.
    o = ("La situación de seguridad en esta zona ya había sido advertida previamente por la Defensoría del "
         "Pueblo, que señaló los riesgos por la disputa entre el ELN y las disidencias.")
    res = RELLENO + "La institución confirmó que acompañará a los familiares de los soldados. " + o + " " + RELLENO
    assert _t(res) == o
