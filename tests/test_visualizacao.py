"""Figuras: constroem sem erro para cada situação possível e geram imagens não vazias."""
import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from endividamento import (EMPRESAS_FANTASIA, Cenario, PerfilRisco, curva_tradeoff,  # noqa: E402
                           gerar_carteira, grade_sensibilidade, recomendar)
from endividamento import visualizacao as vz  # noqa: E402

PERFIL, CEN = PerfilRisco.padrao("Moderado"), Cenario()


class TestFiguras(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def _salva(self, fig, nome):
        with tempfile.TemporaryDirectory() as d:
            caminho = os.path.join(d, nome)
            fig.savefig(caminho, dpi=80)
            self.assertGreater(os.path.getsize(caminho), 10_000, nome)

    def test_painel_para_cada_status(self):
        vistos = set()
        for e in EMPRESAS_FANTASIA:
            rec = recomendar(e, PERFIL, CEN)
            curva = (curva_tradeoff(e, PERFIL, CEN, rec.ofertas, rec.capacidade_maxima, 11)
                     if rec.capacidade_maxima > 0 and rec.status != "reestruturar" else None)
            self._salva(vz.fig_painel(rec, curva), f"{rec.status}.png")
            vistos.add(rec.status)
        self.assertEqual(vistos, {"ok", "sem_credito", "reestruturar"})

    def test_sensibilidade_e_carteira(self):
        e = EMPRESAS_FANTASIA[2]
        xs, ys = np.array([1.25, 1.75, 2.25]), np.array([0.0, 0.1, 0.2])
        g = grade_sensibilidade(e, PERFIL, CEN, "icsd_min", xs, "choque_ebitda", ys)
        self._salva(vz.fig_sensibilidade(g, xs, ys, "icsd_min", "choque_ebitda", (1.5, 0.2)), "s.png")
        recs = [recomendar(x, PERFIL, CEN, completo=False) for x in gerar_carteira(30, seed=2)]
        self._salva(vz.fig_carteira(recs), "c.png")

    def test_benchmark(self):
        dq = pd.DataFrame({"ganho_milp": [1e3, 2e3, 5e3], "ganho_guloso": [1e3, 1.5e3, 4e3]})
        de = pd.DataFrame({"n_ofertas": [10, 20, 40], "highs": [0.02, 0.05, 0.2],
                           "guloso": [0.01, 0.04, 0.3]})
        self._salva(vz.fig_benchmark(dq, de), "b.png")

    def test_formatacao_em_reais(self):
        self.assertEqual(vz.fmt_reais(950), "R$ 950")
        self.assertEqual(vz.fmt_reais(34_000), "R$ 34 mil")
        self.assertEqual(vz.fmt_reais(1_250_000), "R$ 1,2 mi")


if __name__ == "__main__":
    unittest.main()
