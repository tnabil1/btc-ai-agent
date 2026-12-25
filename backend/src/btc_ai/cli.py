"""Commandes : btc-ai check | sync | train | moments | declic | run | versions."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from btc_ai.config import get_settings
from btc_ai.engine_client import EngineClient, EngineError, utcnow

# Avec l'agent qui tourne à côté, des calculs en attente active se bloquent mutuellement. Lu au chargement des bibliothèques.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


def check(settings) -> int:
    client = EngineClient(settings)
    probe = client.probe()
    print(json.dumps(probe, indent=2, ensure_ascii=False))
    print("\nConnexion : OK" if probe["ok"] else "\nConnexion établie, mais des données manquent encore (voir datasets_missing)")
    return 0 if probe["ok"] else 1


def train(settings, models: tuple[str, ...] | None) -> int:
    from btc_ai.dataset import load_or_build
    from btc_ai.registry import Registry
    from btc_ai.store import Store
    from btc_ai.training import Trainer
    store = Store(Path(settings.data_dir) / "agent.db")
    started = utcnow().isoformat()

    def progress(message: str, share: float) -> None:
        logging.info("%3.0f %%  %s", share * 100, message)
        store.set("training", {"state": "running", "progress": round(share, 3), "message": message, "beat": time.time(), "started_at": started})
    try:
        progress("Téléchargement des données du Data Engine", 0)
        client = EngineClient(settings)
        client.sync_datasets(Path(settings.data_dir) / "engine")
        progress("Construction des variables", 0)
        table, sides, aux = load_or_build(settings)
        version = utcnow().strftime("%Y%m%d-%H%M%S")
        bundle, report, oos = Trainer(settings, progress, models).run(table, sides, aux, version)
        registry = Registry(settings.data_dir)
        registry.save(bundle, report, oos)
        accepted, reason = registry.consider(version)
    except Exception as exc:
        store.set("training", {"state": "failed", "message": f"{type(exc).__name__}: {exc}", "started_at": started})
        raise
    store.set("training", {"state": "done", "progress": 1, "message": reason, "started_at": started, "finished_at": utcnow().isoformat(), "version": version})
    print(f"\nVersion {version}, {report['seconds']} s d'entraînement\n")
    print(f"{'Direction':10}{'Modèle':16}{'Gain test':>11}{'Gain final':>12}  Retenu")
    for e in report["comparison"]:
        final = f"{e['holdout']['skill_pct']:+.2f} %" if "holdout" in e else "n.d."
        print(f"{e['side']:10}{e['model']:16}{e['test']['skill_pct']:>+9.2f} %{final:>12}  {'oui' if e['selected'] else ''}")
    print()
    for c in report["checks"]:
        print(f"  {'OK    ' if c['passed'] else 'REFUS '} {c['name']} : {c['detail']}")
    print(f"\n{reason}")
    if not accepted:
        print("L'agent reste en NO TRADE. Il enregistre quand même ses prédictions pour les vérifier en direct.")
    return 0


def moments(settings, minutes: float) -> int:
    import signal

    from btc_ai import features as fx
    from btc_ai.dataset import load_or_build
    from btc_ai.engine_client import load_dataset
    from btc_ai.moments import Context, MomentBook, explore, outcomes
    from btc_ai.plans import MinutePath
    from btc_ai.store import Store
    store, started, asked = Store(Path(settings.data_dir) / "agent.db"), utcnow().isoformat(), {"stop": False}
    store.set("search_stop", False)
    # Ctrl+C termine la boucle proprement : les moments déjà trouvés sont quand même vérifiés.
    signal.signal(signal.SIGINT, lambda *_: asked.update(stop=True))

    def progress(message: str, share: float, extra: dict) -> bool:
        logging.info("%3.0f %%  %s", share * 100, message)
        store.set("search", {"state": "running", "progress": round(share, 3), "message": message, "beat": time.time(), "started_at": started, **extra})
        return not (asked["stop"] or store.get("search_stop", False))
    try:
        folder = Path(settings.data_dir) / "engine"
        progress("Téléchargement des données du Data Engine", 0, {})
        EngineClient(settings).sync_datasets(folder)
        progress("Préparation de la courbe complète", 0, {})
        table, *_ = load_or_build(settings)
        columns = fx.model_columns(table)
        c = Context(table, columns)
        progress("Résultat de chaque heure de la courbe, dans les deux sens", 0, {})
        o = outcomes(c, MinutePath(load_dataset(folder, "1m", ["open_time", "open", "high", "low", "close"])))
        book = MomentBook(settings.data_dir)
        report, tested = explore(c, o, minutes, book.next_run(), progress)
        book.save(report, tested)
    except BaseException as exc:
        store.set("search", {"state": "failed", "message": f"{type(exc).__name__}: {exc}", "started_at": started})
        raise
    found = report["confirmed"]
    message = (f"{found} moment(s) confirmé(s)" if found else "Aucun moment confirmé") + f" sur {len(tested)} vérifié(s) et {report['hypotheses']} hypothèses"
    store.set("search", {"state": "done", "progress": 1, "message": message, "started_at": started, "finished_at": utcnow().isoformat(), "run": report["run"]})
    print(f"\nRecherche {report['run']} : {report['rounds']} tours, {report['hypotheses']} hypothèses, {report['seconds']} s")
    print(f"Meilleur score réel : {report['best_score']}. Meilleur score obtenu par hasard : {report['chance_score']}")
    t = report["tradable"]
    print(f"Heures où un stop de 400 suffit : découverte {t['discovery']:.0%}, vérification {t['confirmation']:.0%}, finale {t['final']:.0%}\n")
    for m in report["moments"]:
        a, b, f = (m["periods"][k] for k in ("discovery", "confirmation", "final"))
        print(f"[{m['status'].upper()}] {m['id']}  {m['side']}  R/R 1:{m['risk_reward']:g}, {m['hours']} h max  ({m['searcher']})")
        print(f"    découverte {a['count']} fois sur {a['weeks']} semaines {a['mean_r']:+.2f} R | vérification {b['count']} fois {b['mean_r'] or 0:+.2f} R (p = {b['p']:.3f}) | final {f['count']} fois {f['mean_r'] or 0:+.2f} R")
        for text in m["criteria"]:
            print(f"      - {text}")
    print(f"\n{message}")
    return 0


def declic(settings, epochs: int) -> int:
    from btc_ai.declic import DeclicBook, hunt
    from btc_ai.engine_client import load_dataset
    from btc_ai.moments import MomentBook
    from btc_ai.store import Store
    store, started = Store(Path(settings.data_dir) / "agent.db"), utcnow().isoformat()
    store.set("search_stop", False)

    def progress(message: str, share: float, extra: dict) -> bool:
        logging.info("%3.0f %%  %s", share * 100, message)
        store.set("search", {"state": "running", "progress": round(share, 3), "message": message, "beat": time.time(), "started_at": started, **extra})
        return not store.get("search_stop", False)
    try:
        folder = Path(settings.data_dir) / "engine"
        progress("Téléchargement des données du Data Engine", 0, {})
        EngineClient(settings).sync_datasets(folder)
        minutes = load_dataset(folder, "1m", ["open_time", "open", "high", "low", "close", "volume", "buy_volume"])
        report, live = hunt(minutes, MomentBook(settings.data_dir).next_run(), progress, epochs=epochs, threads=settings.threads)
        DeclicBook(settings.data_dir).save(report, live)
    except BaseException as exc:
        store.set("search", {"state": "failed", "message": f"{type(exc).__name__}: {exc}", "started_at": started})
        raise
    found = report["confirmed"]
    message = (f"{found} déclic(s) confirmé(s)" if found else "Aucun déclic confirmé") + f" sur {report['tried']} détecteurs"
    store.set("search", {"state": "done", "progress": 1, "message": message, "started_at": started, "finished_at": utcnow().isoformat(), "run": report["run"]})
    print(f"\nRecherche {report['run']} (déclics) : {report['instants']} instants lus sur {report['folds']} périodes, {report['seconds']} s")
    print(f"Objectif : {report['risk_reward']:g} fois le SL en {report['hours']} h au plus, SL jamais touché avant. Seuil corrigé : p < {report['alpha'] / report['tried']:.5f} pour le meilleur\n")
    print(f"{'':7}{'Modèle':24}{'Seuil':11}{'Sens':7}{'Fois':>5}{'Réussis':>9}{'Habituel':>10}{'Net':>9}{'Hasard':>9}{'p':>9}   Dernière année")
    for m in report["triggers"]:
        a, b = m["periods"]["test"], m["periods"]["final"]
        rate = f"{a['moves'] / a['count']:.0%}" if a["count"] else "n.d."
        print(f"{m['id']:7}{report['models'][m['model']]:24}{m['share']:11}{m['side']:7}{a['count']:>5}{rate:>9}{a['usual_moves']:>10.0%}{a['mean_r'] or 0:>+7.2f} R{a['baseline_r']:>+7.2f} R{m['p']:>9.4f}   {b['count']} fois, {b['mean_r'] or 0:+.2f} R")
    for m in [*[x for x in report["triggers"] if x["status"] == "confirmé"], *report["triggers"][:3]][:6]:
        print(f"\n[{m['status'].upper()}] {m['id']}  {m['side']}  {report['models'][m['model']]}, {m['share']}")
        for text in m["criteria"]:
            print(f"      - {text}")
    print(f"\n{message}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="btc-ai", description="BTC AI Intelligence, en simulation uniquement")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="teste la connexion au Data Engine")
    sub.add_parser("sync", help="télécharge les jeux de données")
    trainer = sub.add_parser("train", help="entraîne, compare et propose une version")
    trainer.add_argument("--models", help="liste séparée par des virgules ; tous par défaut")
    finder = sub.add_parser("moments", help="cherche en boucle des moments qui se répètent, puis les vérifie")
    finder.add_argument("--minutes", type=float, default=30, help="durée de la boucle (30 par défaut)")
    trigger = sub.add_parser("declic", help="cherche l'instant précis qui précède un grand mouvement sans toucher le SL")
    trigger.add_argument("--passages", type=int, default=6, help="lectures de la courbe par réseau et par période (6 par défaut)")
    sub.add_parser("run", help="démarre l'agent et son API")
    sub.add_parser("versions", help="liste les versions de modèles")
    args = parser.parse_args()
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if args.command == "check":
            sys.exit(check(settings))
        if args.command == "sync":
            print(EngineClient(settings).sync_datasets(Path(settings.data_dir) / "engine"))
        elif args.command == "train":
            sys.exit(train(settings, tuple(args.models.split(",")) if args.models else None))
        elif args.command == "moments":
            sys.exit(moments(settings, args.minutes))
        elif args.command == "declic":
            sys.exit(declic(settings, args.passages))
        elif args.command == "versions":
            from btc_ai.registry import Registry
            print(json.dumps(Registry(settings.data_dir).versions(), indent=2, ensure_ascii=False))
        else:
            import uvicorn
            uvicorn.run("btc_ai.api.app:create_app", factory=True, host=settings.host, port=settings.port, log_config=None)
    except (EngineError, ValueError) as exc:
        logging.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
