import argparse
import sys

import matplotlib

matplotlib.use("Agg")

from .pipeline import run_analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description="Новости Т-Банка: NLP и реакция TCSG относительно IMOEX")
    parser.add_argument("--download", action="store_true", help="Загрузить полную историю MOEX ISS")
    parser.add_argument("--news", help="Путь к CSV новостей в формате data/raw/news_pilot.csv")
    args = parser.parse_args(argv)
    try:
        result = run_analysis(news_path=args.news, download=args.download)
    except Exception as exc:
        print(f"Анализ не завершён: {exc}", file=sys.stderr)
        if args.download:
            print("Проверьте доступ к iss.moex.com. Для офлайн-пилота уберите --download.", file=sys.stderr)
        return 1
    summary = result["summary"]
    print(f"Публикаций: {summary['publications']}; информационных групп: {summary['information_groups']}")
    print(result["scores"].to_string(index=False))
    if summary["market_status"].startswith("not_downloaded"):
        print("MOEX не загружена: AR/CAR не рассчитывались. Доступен пилот и NLP-базовые модели.")
    print(f"Таблицы: {result['output_dir']}")
    print(f"Отчёт: {result['report_dir'] / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
