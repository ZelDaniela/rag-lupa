from metricas import acierta, contiene, se_abstiene


def test_formatos_de_numero():
    assert contiene("Cuesta $28,500", ["28500"])
    assert contiene("Cuesta 28.500 USD", ["28500"])
    assert contiene("Tarda 6,8 s", ["6.8"])


def test_no_confunde_numeros_parecidos():
    assert not contiene("Son 1500 kg", ["50"])


def test_conflicto_exige_ambos_valores():
    assert not acierta("conflicto", "Cuesta 52000", ["52000", "36200"])


def test_abstencion():
    assert se_abstiene("No tengo información suficiente.")
    assert not se_abstiene("El seguro cuesta 500 USD.")
