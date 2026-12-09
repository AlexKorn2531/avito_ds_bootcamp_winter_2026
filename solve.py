from argparse import ArgumentParser
import json
import re
from math import log1p
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


NUMBER = r"\d+(?:(?:[.,]\d+)|(?:[ \u00a0]\d{3}(?!\d)))*"
SPACE = r"[ \u00a0]*"
UNIT = r"т\.?[ \u00a0]*р\.?|миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тысяч[аиу]?|тыс|тыщ|[ткk]"
CURRENCY = r"рублей|рубля|рубль|руб|р|₽|\$"
MILLIONS = re.compile(
    rf"(\d+){SPACE}(?:млн|миллион(?:а|ов)?)[ \u00a0]+(\d{{2,3}})(?!\w|[.,]\d|[ \u00a0]+\d)",
    re.I,
)
PER_MONTH = rf"{SPACE}/{SPACE}мес(?!\w)"
CLAUSE_BREAK = re.compile(r"[!?;\n]|[.](?:\s+|$)")
BUDGET_WORDS = re.compile(r"\b(?:бюджет|максимум|потолок|располагаю|укладываюсь|уложиться)\b", re.I)
OTHER_COST = re.compile(r"\b(?:доставк\w*|скидк\w*|доплат\w*|залог\w*)\s*(?:за|от|до|стоит|всего)?\s*$", re.I)


def price_pattern(train):
    written = {
        s.strip().lower() for s in train.target
        if s.strip() and s != "NONE" and not re.search(r"\d", s)
    }
    words = "|".join(re.escape(s) for s in sorted(written, key=lambda s: (-len(s), s)))
    number_with_unit = rf"{NUMBER}(?:{SPACE}(?:{UNIT})(?![а-яa-z]))?"
    currency = rf"{SPACE}(?:{CURRENCY})(?!\w)(?:{PER_MONTH})?"
    money = rf"{MILLIONS.pattern}|{number_with_unit}(?:{currency})?"
    if words:
        money += rf"|(?<!\w)(?:{words})(?!\w)"
    return re.compile(money, re.I)


def numeric_value(price):
    millions = MILLIONS.fullmatch(price)
    if millions:
        return int(millions[1]) * 1_000_000 + int(millions[2]) * 1000

    match = re.match(NUMBER, price)
    if not match:
        return None
    number = "".join(match[0].split())
    suffix = price[match.end():].lower().strip()
    scale = 1
    if suffix.startswith(("мил", "мл", "лям")) or suffix == "м":
        scale = 1_000_000
    elif suffix.startswith(("т", "к", "k")):
        scale = 1000
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", number) and (scale == 1 or len(re.findall(r"[.,]", number)) > 1):
        number = re.sub(r"[.,]", "", number)
    try:
        return float(number.replace(",", ".")) * scale
    except ValueError:
        return None


def candidates(data, pattern, contexts_for_tfidf=None):
    features, prices = [], []
    for row_id, chat in enumerate(data.itertuples()):
        messages = json.loads(chat.payload)
        opening = messages[0]["text"].lower() if messages else ""
        topic_words = re.findall(r"[а-яё]{3,}", opening)[:24]
        for i, message in enumerate(messages):
            if message["side"]:
                continue
            text = re.sub(r"<[^>]*>", "|", message["text"])
            for match in pattern.finditer(text):
                price = match[0]
                left, right = text[:match.start()], text[match.end():]
                f = {
                    "category": chat.vertical,
                    "price_form": re.sub(r"\d+", "#", price.lower()),
                    "digits": str(sum(c.isdigit() for c in price)),
                    "price_text": price.lower(),
                    "left_length": log1p(len(left.strip())),
                    "right_length": log1p(len(right.strip())),
                    "first_message": i == 0,
                    "only_price": not (left + right).strip(" .!?\n"),
                    "upper_bound": bool(re.search(r"\d\s*[-–—]\s*$", left)),
                }
                # Для «за 500 заберу» ближайшие слова слева и справа особенно важны.
                contexts = {"left": left.split()[::-1], "right": right.split()}
                # У соседних сумм может быть разный смысл: предложение и доставка.
                local_left = CLAUSE_BREAK.split(left)[-1]
                local_right = CLAUSE_BREAK.split(right)[0]
                contexts["same_left"] = local_left.split()[::-1][:4]
                contexts["same_right"] = local_right.split()[:4]
                f["budget_words"] = bool(BUDGET_WORDS.search(local_left + " " + local_right))
                f["other_cost"] = bool(OTHER_COST.search(local_left))
                # Отдельный вопрос о доставке товара относится к расходам на пересылку.
                if chat.vertical == "Goods" and re.fullmatch(r"\s*(?:а\s+)?есть\s+доставка\s+за\s*", local_left, re.I) and "?" in right[:4]:
                    continue
                digits = re.sub(r"\D", "", price)
                f["trailing_zeros"] = str(len(digits) - len(digits.rstrip("0")))
                f["chat_length"] = log1p(len(messages))
                f["turn"] = log1p(i)
                f["more_numbers_left"] = bool(re.search(r"\d", left))
                f["more_numbers_right"] = bool(re.search(r"\d", right))
                f["question"] = "?" in right[:16]
                f["another_charge"] = f["other_cost"] and f["more_numbers_left"]
                # Тройки символов сохраняют общие части слов даже при опечатках.
                for side, window in (("before", left[-20:]), ("after", right[:20])):
                    window = re.sub(r"\d+", "#", window.lower())
                    for j in range(len(window) - 2):
                        f[f"{side}_{window[j:j+3]}"] = True
                if i > 0:
                    f["previous_seller"] = messages[i - 1]["side"]
                    f["previous_price"] = bool(pattern.search(messages[i - 1]["text"]))
                    contexts["previous"] = messages[i - 1]["text"].split()
                if i + 1 < len(messages):
                    contexts["reply"] = messages[i + 1]["text"].split()
                for side, tokens in contexts.items():
                    for j, token in enumerate(tokens[:8]):
                        word = token.lower().strip(".,?!:")[:7]
                        f[f"{side}_{word}"] = True
                        if j < 3:
                            f[f"{side}_{j}_{word[:4]}"] = True
                        if j == 0:
                            f[f"nearest_{side}"] = word
                # В транспорте и услугах одни и те же числа встречаются в разных ролях.
                for key in ("digits", "price_form", "nearest_left", "nearest_right"):
                    f[f"{chat.vertical}_{key}"] = f.get(key, "")
                if contexts_for_tfidf is not None:
                    f["near_start"] = str(min(len(local_left.split()), 5))
                    f["near_end"] = str(min(len(local_right.split()), 5))
                    f["relative_turn"] = (i + 1) / len(messages)
                    for token in topic_words:
                        f["topic_" + token[:6]] = True
                    window = left[-90:] + " ЦЕНА " + right[:90]
                    contexts_for_tfidf.append(re.sub(r"\d+", "0", window))
                features.append(f)
                prices.append((row_id, price))
    return features, prices


def fit(train, *, use_text=True):
    pattern = price_pattern(train)
    texts = [] if use_text else None
    features, prices = candidates(train, pattern, texts)
    targets = train.target.str.strip().tolist()
    labels = [price == targets[row] for row, price in prices]
    classifier = make_pipeline(
        DictVectorizer(), LogisticRegression(C=0.07, solver="liblinear", max_iter=150)
    ).fit(features, labels)
    text_model = None
    if use_text:
        text_model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True),
            LogisticRegression(C=8, solver="liblinear", max_iter=150),
        ).fit(texts, labels)
    return (classifier, text_model), pattern


def candidate_scores(model, features, texts):
    classifier, text_model = model
    scores = classifier.predict_proba(features)[:, 1]
    if text_model is not None:
        scores = 0.8 * scores + 0.2 * text_model.predict_proba(texts)[:, 1]
    return scores


def predict(model, data, pattern, threshold, specialist=None):
    texts = [] if model[1] is not None else None
    features, prices = candidates(data, pattern, texts)
    offers = [[] for _ in range(len(data))]
    if features:
        scores = candidate_scores(model, features, texts)
        if specialist is not None:
            scores = (scores + candidate_scores(specialist, features, texts)) / 2
        for (row, price), probability in zip(prices, scores):
            if probability >= threshold:
                offers[row].append((probability, price))

    answer = []
    for chat in offers:
        if not chat:
            answer.append("NONE")
            continue
        confidence, best = max(chat)
        value = numeric_value(best)
        for probability, price in chat:
            other = numeric_value(price)
            if value is not None and other is not None and other > value and probability >= confidence - 0.2:
                best, value = price, other
        answer.append(best)
    return answer


def solve(train, data):
    general, pattern = fit(train)
    specialist, _ = fit(train[train.vertical == "Services"])
    realty, realty_pattern = fit(train, use_text=False)

    answer = data[["chat_id"]].copy()
    answer["target_price"] = "NONE"
    services = data.vertical == "Services"
    homes = data.vertical == "Realty"
    other = ~(services | homes)
    answer.loc[other, "target_price"] = predict(general, data[other], pattern, 0.35)
    answer.loc[services, "target_price"] = predict(general, data[services], pattern, 0.25, specialist)
    answer.loc[homes, "target_price"] = predict(realty, data[homes], realty_pattern, 0.35)
    return answer


def main():
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    paths = [args.data_dir / name for name in ("train.csv", "val.csv", "test.csv")]
    if args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("--output points to an input file")
    train, val, test = [
        pd.read_csv(path, dtype=str, keep_default_na=False) for path in paths
    ]
    if args.validate:
        training = train[~train.chat_id.isin(val.chat_id) & ~train.payload.isin(val.payload)]
        validation = val.assign(prediction=solve(training, val).target_price)
        scores = []
        for category, group in validation.groupby("vertical"):
            target, prediction = group.target, group.prediction
            correct = ((prediction == target) & (target != "NONE")).sum()
            denominator = (prediction != "NONE").sum() + (target != "NONE").sum()
            scores.append(2 * correct / max(denominator, 1))
            print(f"{category}: {scores[-1]:.5f}", flush=True)
        print(f"macro-F1: {sum(scores) / len(scores):.5f}", flush=True)

    answer = solve(pd.concat([train, val], ignore_index=True), test)
    answer.to_csv(args.output, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()


