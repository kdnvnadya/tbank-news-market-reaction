"""Прозрачные NLP-базовые модели; ручные темы не определяются по доходности."""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

TOPIC_RULES = [
    ("rebranding", r"ребрендинг|смен\w* названи|переименован"),
    ("legal", r"\bсуд\w*\b|ответственност|\bиск\w*\b|штраф"),
    ("buyback", r"выкуп\w*.{0,50}(собственн|акци)|buyback"),
    ("dividends", r"дивиденд"),
    ("guidance", r"\bждет\b|прогноз|ожида\w*.{0,30}рост"),
    ("financial_results", r"прибыл|мсфо|рсбу|кредитн\w* портфел"),
    ("capital_and_deals", r"допэмисс|покупк|приобрет|стал владельцем|продал|права требования"),
]
NEGATIVE_TERMS = [r"не выплачив\w* дивиденд", r"\bсуд\w*\b", r"ответственност",
                  r"штраф", r"убыт", r"снижен\w* прибыл", r"сокращен\w* прибыл"]
POSITIVE_TERMS = [r"увелич\w*.{0,50}прибыл", r"прибыл.{0,50}вырос",
                  r"рост\w* чист\w* прибыл", r"выкуп\w*.{0,50}собственн\w* акци",
                  r"вернуться к выплате дивиденд", r"утвердил дивидендн\w* политик"]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("ё", "е")
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%]", " ", text)).strip()


def topic_by_rules(text):
    text = normalize_text(text)
    return next((label for label, rule in TOPIC_RULES if re.search(rule, text)), "other")


def sentiment_by_rules(text):
    text = normalize_text(text)
    negative = [match.group() for rule in NEGATIVE_TERMS for match in re.finditer(rule, text)]
    positive = [match.group() for rule in POSITIVE_TERMS for match in re.finditer(rule, text)]
    label = "mixed" if negative and positive else (
        "negative" if negative else "positive" if positive else "neutral"
    )
    return {"sentiment_rule": label, "sentiment_evidence": "; ".join(negative + positive)}


def annotate_news(news):
    frame = news.copy()
    frame["text_clean"] = frame["headline"].map(normalize_text)
    frame["duplicate_headline"] = frame["text_clean"].duplicated(keep=False)
    frame["topic_rule"] = frame["headline"].map(topic_by_rules)
    sentiment = pd.DataFrame(frame["headline"].map(sentiment_by_rules).tolist(), index=frame.index)
    return pd.concat([frame, sentiment], axis=1)


def temporal_topic_baseline(news, test_fraction=0.3):
    """Фиксированный временной holdout, без настройки по тестовой части.

    Даты не разрываются. Группы, продолжающиеся после границы, удаляются из train.
    Тест содержит все последующие публикации, включая новые для обучения темы.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction должна находиться между 0 и 1")
    frame = news.sort_values("published_at_msk").reset_index(drop=True)
    normalized = frame["headline"].map(normalize_text)
    frame = frame.loc[~normalized.duplicated()].reset_index(drop=True)
    dates = frame["published_at_msk"].dt.normalize()
    unique_dates = dates.drop_duplicates().sort_values().to_numpy()
    if len(unique_dates) < 2:
        raise ValueError("Для временной проверки нужны хотя бы две даты")
    n_test_dates = min(len(unique_dates) - 1, max(1, int(np.ceil(len(unique_dates) * test_fraction))))
    cutoff = unique_dates[-n_test_dates]
    test = frame.loc[dates >= cutoff].copy()
    candidate_train = frame.loc[dates < cutoff].copy()
    overlap = set(candidate_train["information_group"]) & set(test["information_group"])
    train = candidate_train.loc[~candidate_train["information_group"].isin(overlap)].copy()
    if len(train) < 2 or train["topic_manual"].nunique() < 2:
        raise ValueError("После разделения недостаточно данных или классов для обучения")
    models = {
        "most_frequent": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": make_pipeline(
            TfidfVectorizer(preprocessor=normalize_text, lowercase=False,
                            ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=21),
        ),
    }
    labels = sorted(frame["topic_manual"].unique())
    predictions = test[["news_id", "published_at_msk", "headline", "topic_manual"]].copy()
    records, reports = [], {}
    for name, model in models.items():
        model.fit(train["headline"], train["topic_manual"])
        predicted = model.predict(test["headline"])
        predictions[name] = predicted
        records.append({"model": name, "train_n": len(train), "test_n": len(test),
                        "macro_f1_all_topics": f1_score(
                            test["topic_manual"], predicted, labels=labels,
                            average="macro", zero_division=0)})
        reports[name] = pd.DataFrame(classification_report(
            test["topic_manual"], predicted, labels=labels, output_dict=True,
            zero_division=0,
        )).T
    diagnostics = {
        "cutoff_msk": pd.Timestamp(cutoff).isoformat(),
        "train_n": len(train), "test_n": len(test),
        "duplicate_headlines_excluded": len(news) - len(frame),
        "train_information_groups": train["information_group"].nunique(),
        "test_information_groups": test["information_group"].nunique(),
        "purged_information_groups": sorted(overlap),
        "unseen_test_topics": sorted(set(test["topic_manual"]) - set(train["topic_manual"])),
        "topics_without_test_support": sorted(set(labels) - set(test["topic_manual"])),
        "warning": "Пилот с малой выборкой; правила созданы по этому корпусу, их совпадение с разметкой не является независимой оценкой качества.",
    }
    return pd.DataFrame(records), predictions, reports, diagnostics
