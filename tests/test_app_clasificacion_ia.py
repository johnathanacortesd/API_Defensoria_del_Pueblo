# -*- coding: utf-8 -*-
"""Smoke de la app: la clasificación con IA es opcional y viene apagada."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app.py')


def _app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets['APP_PASSWORD'] = 'prueba'
    at.secrets['REGIONES_CSV_URL'] = 'http://localhost/regiones.csv'
    at.secrets['INTERNET_CSV_URL'] = 'http://localhost/internet.csv'
    at.session_state['password_correct'] = True
    return at.run()


def test_casilla_de_clasificacion_con_ia_apagada_por_defecto():
    at = _app()
    assert not at.exception
    casillas = [c for c in at.checkbox if c.label.startswith('Clasificar tono y subtema con IA')]
    assert len(casillas) == 1
    assert casillas[0].value is False
    assert 'claude-sonnet-5-5' in casillas[0].label


def test_resumen_de_clasificacion_en_resultados():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets['APP_PASSWORD'] = 'prueba'
    at.secrets['REGIONES_CSV_URL'] = 'http://localhost/regiones.csv'
    at.secrets['INTERNET_CSV_URL'] = 'http://localhost/internet.csv'
    s = at.session_state
    s['password_correct'] = True
    s['processing_complete'] = True
    for k, v in {'total_rows': 3, 'unique_rows': 2, 'duplicates': 1, 'process_duration': '00:05',
                 'output_data': b'x', 'output_filename': 'salida.xlsx'}.items():
        s[k] = v
    s['clasificacion_resumen'] = {
        'clasificadas_ia': 2, 'del_consolidado': 0, 'duplicadas_archivo': 1, 'duplicadas_consolidado': 0,
        'tonos': {'Positivo': 1, 'Neutro': 1}, 'subtemas_nuevos': ['Hecho uno'], 'unificados': [],
        'dudosos': [{'Fila': 2, 'ID Noticia': 1, 'Título': 'T', 'Tono': 'Neutro', 'Subtema': 'Hecho uno',
                     'Motivo': 'No es claro'}]}
    at.run()
    assert not at.exception
    assert any('Clasificación con IA: 2 notas' in m.value for m in at.success)
    assert any('Positivo 1 (50,0 %)' in c.value for c in at.caption)
    assert len(at.dataframe) >= 1


def test_error_de_clasificacion_se_avisa_y_entrega_limpio():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets['APP_PASSWORD'] = 'prueba'
    at.secrets['REGIONES_CSV_URL'] = 'http://localhost/regiones.csv'
    at.secrets['INTERNET_CSV_URL'] = 'http://localhost/internet.csv'
    s = at.session_state
    s['password_correct'] = True
    s['processing_complete'] = True
    for k, v in {'total_rows': 1, 'unique_rows': 1, 'duplicates': 0, 'process_duration': '00:01',
                 'output_data': b'x', 'output_filename': 'salida.xlsx'}.items():
        s[k] = v
    s['clasificacion_error'] = 'sin conexión'
    at.run()
    assert not at.exception
    assert any('sin clasificar' in w.value for w in at.warning)
