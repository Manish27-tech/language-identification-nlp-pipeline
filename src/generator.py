"""Deterministic synthetic multilingual comment stream."""

from __future__ import annotations

import random

from .config import LANGUAGES, TARGET, TEXT_COLUMN
from .text import compute_text_stats

BANKS = {
    "en": {
        "things": ["platform", "billing", "search", "onboarding", "analytics", "mobile", "support", "security"],
        "topics": ["release", "roadmap", "pricing", "migration", "API", "tutorial", "benchmark", "design"],
        "templates": [
            "The {thing} team shared an update about the {topic} plan.",
            "We reviewed the {topic} metrics after the {thing} demo.",
            "Could you add one more example to the {topic} guide for {thing}?",
            "Thanks for documenting the {topic} migration; the {thing} checklist helped.",
            "The {thing} dashboard now loads faster on mobile.",
            "Our {topic} pilot reached a milestone this week.",
            "I disagree with the {topic} estimate, but the {thing} reasoning is clear.",
            "Please file a ticket if the {thing} behaviour continues.",
            "The {topic} notes are clear, practical, and well organized.",
            "We should test the {thing} flow before the {topic} release.",
        ],
        "greetings": ["Thanks,", "Quick note:", "Hi team,", "Context:"],
        "suffixes": ["Thoughts?", "Happy to help with the details.", "We can discuss this tomorrow."],
    },
    "es": {
        "things": ["plataforma", "facturación", "búsqueda", "incorporación", "analítica", "móvil", "soporte", "seguridad"],
        "topics": ["lanzamiento", "hoja de ruta", "precios", "migración", "API", "tutorial", "evaluación", "diseño"],
        "templates": [
            "El equipo de {thing} compartió una actualización sobre el plan de {topic}.",
            "Revisamos las métricas de {topic} después de la demo de {thing}.",
            "¿Podrías añadir otro ejemplo a la guía de {topic} para {thing}?",
            "Gracias por documentar la migración de {topic}; la lista de {thing} ayudó.",
            "El panel de {thing} ahora carga más rápido en el móvil.",
            "Nuestro piloto de {topic} alcanzó un hito esta semana.",
            "No estoy de acuerdo con la estimación de {topic}, pero el razonamiento de {thing} es claro.",
            "Por favor, abre un ticket si el comportamiento de {thing} continúa.",
            "Las notas de {topic} son claras, prácticas y están bien organizadas.",
            "Deberíamos probar el flujo de {thing} antes del lanzamiento de {topic}.",
        ],
        "greetings": ["Hola,", "Gracias,", "Nota rápida:", "Contexto:"],
        "suffixes": ["¿Qué opinan?", "Con gusto comparto los detalles.", "Podemos hablarlo mañana."],
    },
    "fr": {
        "things": ["plateforme", "facturation", "recherche", "intégration", "analytique", "mobile", "support", "sécurité"],
        "topics": ["lancement", "feuille de route", "tarifs", "migration", "API", "tutoriel", "évaluation", "conception"],
        "templates": [
            "L'équipe {thing} a partagé une mise à jour du plan de {topic}.",
            "Nous avons revu les métriques de {topic} après la démo de {thing}.",
            "Pourriez-vous ajouter un exemple au guide {topic} pour {thing} ?",
            "Merci d'avoir documenté la migration {topic} ; la liste {thing} a aidé.",
            "Le tableau de bord {thing} charge plus vite sur mobile.",
            "Notre pilote {topic} a atteint une étape cette semaine.",
            "Je ne suis pas d'accord avec l'estimation {topic}, mais le raisonnement {thing} est clair.",
            "Merci d'ouvrir un ticket si le comportement de {thing} persiste.",
            "Les notes {topic} sont claires, pratiques et bien organisées.",
            "Nous devrions tester le flux {thing} avant le lancement {topic}.",
        ],
        "greetings": ["Bonjour,", "Merci,", "Note rapide :", "Contexte :"],
        "suffixes": ["Des avis ?", "Je peux partager les détails.", "Nous pouvons en parler demain."],
    },
    "de": {
        "things": ["Plattform", "Abrechnung", "Suche", "Onboarding", "Analytik", "Mobile", "Support", "Sicherheit"],
        "topics": ["Release", "Roadmap", "Preise", "Migration", "API", "Tutorial", "Benchmark", "Design"],
        "templates": [
            "Das {thing}-Team hat ein Update zum {topic}-Plan geteilt.",
            "Wir haben die {topic}-Metriken nach der {thing}-Demo geprüft.",
            "Könntest du ein weiteres Beispiel in den {topic}-Leitfaden für {thing} aufnehmen?",
            "Danke für die Dokumentation der {topic}-Migration; die {thing}-Checkliste hat geholfen.",
            "Das {thing}-Dashboard lädt auf dem Handy jetzt schneller.",
            "Unser {topic}-Pilot hat diese Woche einen Meilenstein erreicht.",
            "Ich widerspreche der {topic}-Schätzung, aber die {thing}-Begründung ist klar.",
            "Bitte erstelle ein Ticket, wenn das {thing}-Verhalten weiterhin auftritt.",
            "Die {topic}-Notizen sind klar, praktisch und gut organisiert.",
            "Wir sollten den {thing}-Ablauf vor dem {topic}-Release testen.",
        ],
        "greetings": ["Hallo,", "Danke,", "Kurze Notiz:", "Kontext:"],
        "suffixes": ["Was meint ihr?", "Ich teile gern die Details.", "Wir können morgen darüber sprechen."],
    },
    "pt": {
        "things": ["plataforma", "faturamento", "busca", "integração", "análise", "celular", "suporte", "segurança"],
        "topics": ["lançamento", "roteiro", "preços", "migração", "API", "tutorial", "avaliação", "design"],
        "templates": [
            "A equipe de {thing} compartilhou uma atualização sobre o plano de {topic}.",
            "Revisamos as métricas de {topic} depois da demonstração de {thing}.",
            "Você poderia adicionar outro exemplo ao guia de {topic} para {thing}?",
            "Obrigado por documentar a migração de {topic}; a lista de {thing} ajudou.",
            "O painel de {thing} agora carrega mais rápido no celular.",
            "Nosso piloto de {topic} alcançou um marco esta semana.",
            "Discordo da estimativa de {topic}, mas o raciocínio de {thing} é claro.",
            "Por favor, abra um chamado se o comportamento de {thing} continuar.",
            "As notas de {topic} são claras, práticas e bem organizadas.",
            "Deveríamos testar o fluxo de {thing} antes do lançamento de {topic}.",
        ],
        "greetings": ["Olá,", "Obrigado,", "Nota rápida:", "Contexto:"],
        "suffixes": ["O que acham?", "Posso compartilhar os detalhes.", "Podemos conversar amanhã."],
    },
    "it": {
        "things": ["piattaforma", "fatturazione", "ricerca", "integrazione", "analisi", "mobile", "supporto", "sicurezza"],
        "topics": ["lancio", "roadmap", "prezzi", "migrazione", "API", "tutorial", "valutazione", "design"],
        "templates": [
            "Il team {thing} ha condiviso un aggiornamento sul piano di {topic}.",
            "Abbiamo rivisto le metriche {topic} dopo la demo di {thing}.",
            "Potresti aggiungere un altro esempio alla guida {topic} per {thing}?",
            "Grazie per aver documentato la migrazione {topic}; la lista {thing} è stata utile.",
            "La dashboard {thing} ora si carica più velocemente sul telefono.",
            "Il nostro pilota {topic} ha raggiunto un traguardo questa settimana.",
            "Non sono d'accordo con la stima {topic}, ma il ragionamento {thing} è chiaro.",
            "Apri un ticket se il comportamento di {thing} continua.",
            "Le note {topic} sono chiare, pratiche e ben organizzate.",
            "Dovremmo testare il flusso {thing} prima del lancio {topic}.",
        ],
        "greetings": ["Ciao,", "Grazie,", "Nota rapida:", "Contesto:"],
        "suffixes": ["Che ne pensate?", "Posso condividere i dettagli.", "Possiamo parlarne domani."],
    },
}


def _sentence(rng: random.Random, code: str) -> str:
    bank = BANKS[code]
    template = rng.choice(bank["templates"])
    return template.format(thing=rng.choice(bank["things"]), topic=rng.choice(bank["topics"]))


def _comment(rng: random.Random, code: str) -> str:
    bank = BANKS[code]
    sentences = [_sentence(rng, code)]
    if rng.random() < 0.45:
        sentences.append(_sentence(rng, code))
    text = " ".join(sentences)
    if rng.random() < 0.22:
        text = f"{rng.choice(bank['greetings'])} {text}"
    if rng.random() < 0.18:
        text = f"{text} {rng.choice(bank['suffixes'])}"
    if rng.random() < 0.08:
        text = text.upper()
    return text


def _row(rng: random.Random, code: str, index: int) -> dict:
    text = _comment(rng, code)
    label = code
    if rng.random() < 0.03:
        alternatives = [candidate for candidate in LANGUAGES if candidate != code]
        label = rng.choice(alternatives)
    row = {"text_id": f"L{index:05d}", TEXT_COLUMN: text}
    row.update(compute_text_stats(text))
    row[TARGET] = label
    return row


def build_dataset(
    train_per_language: int = 640,
    test_per_language: int = 160,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for code in LANGUAGES:
        for _ in range(train_per_language):
            row = _row(rng, code, len(rows))
            row["split"] = "train"
            rows.append(row)
        for _ in range(test_per_language):
            row = _row(rng, code, len(rows))
            row["split"] = "test"
            rows.append(row)
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["text_id"] = f"L{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        LANGUAGES[code]: sum(row[TARGET] == code for row in selected)
        for code in LANGUAGES
    }
