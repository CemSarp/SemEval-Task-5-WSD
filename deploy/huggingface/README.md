---
title: Sense Plausibility Lab
emoji: 📖
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: How plausible is a word's meaning in a story?
---

# Sense Plausibility Lab

Live demo of Group 20's SemEval-2026 Task 5 system (DeBERTa-v3-large + LoRA + QuadPool + SemCor stage).
Rate how plausible each meaning of an ambiguous word is in a short story, see which sentences changed the rating,
explore the AmbiStory dev/test sets and the experiment results.

Code, notebooks and report: https://github.com/CemSarp/SemEval-Task-5-WSD

Runs on the free CPU tier: the first visit after a sleep loads the model for about a minute.
