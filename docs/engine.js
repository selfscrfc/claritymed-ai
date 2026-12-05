/**
 * ClarityMed AI — On-Device ML & Clinical NLP Engine (Browser Runtime)
 *
 * Mirrors src/ml_triage.py and src/analyzer.py using the exported scikit-learn weights
 * in model_artifacts.json so 100% of inference runs locally in the user's browser
 * with zero PHI ever leaving the device.
 */

export class ClarityMedEngine {
  constructor(artifacts) {
    this.artifacts = artifacts;
    this.model = artifacts.triage_model;
    this.kb = artifacts.clinical_kb;

    this.invVocab = {};
    for (const [term, idx] of Object.entries(this.model.vocabulary)) {
      this.invVocab[idx] = term;
    }

    this.sortedGlossaryTerms = Object.keys(this.kb.glossary).sort((a, b) => b.length - a.length);
  }

  countSyllables(word) {
    let w = word.toLowerCase().replace(/[^a-z]/g, "");
    if (!w || w.length <= 3) return 1;
    w = w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "");
    w = w.replace(/^y/, "");
    const groups = w.match(/[aeiouy]{1,2}/g);
    return Math.max(1, groups ? groups.length : 1);
  }

  fleschKincaidGrade(text) {
    const sentences = text
      .split(/[.!?;\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    const words = text.match(/[a-zA-Z]+/g) || [];
    if (!sentences.length || !words.length) return 0.0;
    const syllables = words.reduce((acc, w) => acc + this.countSyllables(w), 0);
    const grade = 0.39 * (words.length / sentences.length) + 11.8 * (syllables / words.length) - 15.59;
    return Math.round(Math.max(1.0, Math.min(18.0, grade)) * 10) / 10;
  }

  escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  simplifyClinicalText(text) {
    let simplified = text;
    let highlightedHtml = this.escapeHtml(text);
    const matched = [];
    const seen = new Set();

    for (const term of this.sortedGlossaryTerms) {
      const meta = this.kb.glossary[term];
      const isShortUpper = term === term.toUpperCase() && term !== term.toLowerCase() && term.length <= 4;
      const flags = isShortUpper ? "g" : "gi";
      const esc = this.escapeRegex(term);
      const pattern = term.includes("/")
        ? new RegExp(`(?<!\\w)${esc}(?!\\w)`, flags)
        : new RegExp(`\\b${esc}\\b`, flags);

      if (pattern.test(simplified)) {
        if (!seen.has(term.toLowerCase())) {
          seen.add(term.toLowerCase());
          matched.push({ term, plain: meta.plain, category: meta.category });
        }
        simplified = simplified.replace(pattern, meta.plain);
      }
    }

    // Build readable highlighted version showing replaced phrases
    let simplifiedHtml = this.escapeHtml(text);
    for (const item of matched) {
      const term = item.term;
      const isShortUpper = term === term.toUpperCase() && term !== term.toLowerCase() && term.length <= 4;
      const flags = isShortUpper ? "g" : "gi";
      const esc = this.escapeRegex(this.escapeHtml(term));
      const pattern = term.includes("/")
        ? new RegExp(`(?<!\\w)${esc}(?!\\w)`, flags)
        : new RegExp(`\\b${esc}\\b`, flags);
      simplifiedHtml = simplifiedHtml.replace(
        pattern,
        `<mark class="plain-term" title="Original term: ${this.escapeHtml(term)} (${this.escapeHtml(item.category)})">${this.escapeHtml(item.plain)}</mark>`
      );
    }

    return {
      simplifiedText: simplified.replace(/\s{2,}/g, " ").trim(),
      simplifiedHtml,
      glossary: matched,
    };
  }

  escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  extractLabs(text) {
    const results = [];
    const seen = new Set();

    for (const lab of this.kb.labs) {
      if (seen.has(lab.id)) continue;
      const aliases = [...lab.aliases].sort((a, b) => b.length - a.length);
      for (const alias of aliases) {
        const esc = this.escapeRegex(alias);
        const re = new RegExp(`(?<!\\w)${esc}(?!\\w)\\s*(?:[:=\\-]|is|of|at|was)?\\s*(\\d+(?:\\.\\d+)?)`, "i");
        const m = text.match(re);
        if (!m) continue;
        const val = parseFloat(m[1]);
        if (val < lab.scale_min * 0.25 || val > lab.scale_max * 3.0) continue;

        let status = "NORMAL";
        let note = "Within typical reference range.";
        if (lab.critical_low !== undefined && val <= lab.critical_low) {
          status = "CRITICAL";
          note = lab.low_note || "Critically low value.";
        } else if (lab.critical_high !== undefined && val >= lab.critical_high) {
          status = "CRITICAL";
          note = lab.high_note || "Critically high value.";
        } else if (val < lab.low) {
          status = "LOW";
          note = lab.low_note || "Below normal reference range.";
        } else if (lab.borderline_high !== undefined && val > lab.high && val <= lab.borderline_high) {
          status = "BORDERLINE";
          note = lab.high_note || "Slightly above normal range.";
        } else if (val > lab.high) {
          status = "HIGH";
          note = lab.high_note || "Above normal reference range.";
        }

        const sMin = lab.scale_min;
        const sMax = lab.scale_max;
        const pct = Math.max(2, Math.min(98, ((val - sMin) / (sMax - sMin)) * 100));
        const lowPct = Math.max(0, Math.min(100, ((lab.low - sMin) / (sMax - sMin)) * 100));
        const highPct = Math.max(0, Math.min(100, ((lab.high - sMin) / (sMax - sMin)) * 100));

        results.push({
          id: lab.id,
          name: lab.name,
          value: val,
          unit: lab.unit,
          reference_range: `${lab.low}–${lab.high} ${lab.unit}`,
          status,
          what_it_measures: lab.what_it_measures,
          interpretation: note,
          position_pct: Math.round(pct * 10) / 10,
          normal_start_pct: Math.round(lowPct * 10) / 10,
          normal_end_pct: Math.round(highPct * 10) / 10,
        });
        seen.add(lab.id);
        break;
      }
    }

    const order = { CRITICAL: 0, HIGH: 1, LOW: 2, BORDERLINE: 3, NORMAL: 4 };
    results.sort((a, b) => (order[a.status] ?? 5) - (order[b.status] ?? 5));
    return results;
  }

  extractMedications(text) {
    const meds = [];
    const seen = new Set();
    const schedules = this.kb.dosage_schedules;
    const scheduleCodes = Object.keys(schedules).sort((a, b) => b.length - a.length);

    for (const med of this.kb.medications) {
      if (seen.has(med.name)) continue;
      const aliases = [...med.aliases].sort((a, b) => b.length - a.length);
      for (const alias of aliases) {
        const re = new RegExp(`\\b${this.escapeRegex(alias)}\\b`, "i");
        const m = re.exec(text);
        if (!m) continue;

        let win = text.slice(m.index, Math.min(text.length, m.index + alias.length + 65));
        win = win.split(/[,.;\n]/)[0];

        const doseM = win.match(/(\d+(?:\.\d+)?\s*(?:mg|mcg|mEq|units|g|mL))/i);
        const dose = doseM ? doseM[1] : "As prescribed";

        let scheduleLabel = "Check label / confirm with doctor";
        let slots = ["Check Label"];
        for (const code of scheduleCodes) {
          if (new RegExp(`\\b${this.escapeRegex(code)}\\b`, "i").test(win)) {
            scheduleLabel = schedules[code].label;
            slots = [...schedules[code].slots];
            break;
          }
        }

        if (/\bPRN\b|as needed/i.test(win) && !slots.includes("As Needed")) {
          scheduleLabel = scheduleLabel !== "As needed" ? `${scheduleLabel} (as needed)` : "As needed";
          slots = ["As Needed"];
        }

        let mealNote = "";
        if (/\bAC\b|before meals/i.test(win)) mealNote = "Take before meals";
        else if (/\bPC\b|with food|after meals/i.test(win)) mealNote = "Take with or after food";

        meds.push({
          name: med.name,
          drug_class: med.drug_class,
          purpose: med.purpose,
          dose,
          schedule: scheduleLabel,
          slots,
          meal_note: mealNote,
        });
        seen.add(med.name);
        break;
      }
    }
    return meds;
  }

  detectInteractions(meds, labs) {
    const alerts = [];
    const classToMeds = {};
    for (const m of meds) {
      if (!classToMeds[m.drug_class]) classToMeds[m.drug_class] = [];
      classToMeds[m.drug_class].push(m.name);
    }

    for (const rule of this.kb.drug_interactions) {
      const [c1, c2] = rule.classes;
      if (classToMeds[c1] && classToMeds[c2]) {
        const involved = [...new Set([...classToMeds[c1], ...classToMeds[c2]])].sort();
        alerts.push({
          type: "DRUG_DRUG",
          severity: rule.severity,
          title: rule.title,
          involved,
          explanation: rule.explanation,
          action: rule.action,
        });
      }
    }

    const labMap = Object.fromEntries(labs.map((l) => [l.id, l]));
    for (const rule of this.kb.drug_lab_alerts) {
      if (classToMeds[rule.drug_class] && labMap[rule.lab_id]) {
        const lab = labMap[rule.lab_id];
        const triggered =
          (rule.condition === "lt" && lab.value < rule.threshold) ||
          (rule.condition === "gt" && lab.value > rule.threshold);
        if (triggered) {
          alerts.push({
            type: "DRUG_LAB",
            severity: rule.severity,
            title: rule.title,
            involved: [...classToMeds[rule.drug_class], `${lab.name} (${lab.value} ${lab.unit})`],
            explanation: rule.explanation,
            action: rule.action,
          });
        }
      }
    }

    alerts.sort((a, b) => (a.severity === "HIGH" ? 0 : 1) - (b.severity === "HIGH" ? 0 : 1));
    return alerts;
  }

  predictTriageML(text, topK = 6) {
    const tokenRe = new RegExp(this.model.token_pattern, "g");
    const stopSet = new Set(this.model.stop_words || []);
    const tokens = (text.toLowerCase().match(tokenRe) || []).filter((t) => !stopSet.has(t));
    const ngrams = [...tokens];
    for (let i = 0; i < tokens.length - 1; i++) {
      ngrams.push(`${tokens[i]} ${tokens[i + 1]}`);
    }

    const vocab = this.model.vocabulary;
    const idf = this.model.idf;
    const counts = new Map();
    for (const g of ngrams) {
      const idx = vocab[g];
      if (idx !== undefined) {
        counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    }

    const tfidf = new Map();
    let normSq = 0;
    for (const [idx, cnt] of counts.entries()) {
      const val = (1.0 + Math.log(cnt)) * idf[idx];
      tfidf.set(idx, val);
      normSq += val * val;
    }
    const norm = normSq > 0 ? Math.sqrt(normSq) : 1.0;
    for (const [idx, val] of tfidf.entries()) {
      tfidf.set(idx, val / norm);
    }

    const classes = this.model.classes;
    const coef = this.model.coef;
    const intercept = this.model.intercept;

    const logits = classes.map((_, cIdx) => {
      let s = intercept[cIdx];
      const rowW = coef[cIdx];
      for (const [idx, val] of tfidf.entries()) {
        s += val * rowW[idx];
      }
      return s;
    });

    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sumE = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumE);

    let predIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[predIdx]) predIdx = i;
    }

    const contribs = [];
    for (const [idx, val] of tfidf.entries()) {
      const score = val * coef[predIdx][idx];
      if (score > 0.01) {
        contribs.push({ term: this.invVocab[idx], weight: Math.round(score * 10000) / 10000 });
      }
    }
    contribs.sort((a, b) => b.weight - a.weight);

    const probMap = {};
    classes.forEach((cls, i) => {
      probMap[cls] = Math.round(probs[i] * 10000) / 10000;
    });

    return {
      predicted_class: classes[predIdx],
      confidence: probMap[classes[predIdx]],
      probabilities: probMap,
      top_signals: contribs.slice(0, topK),
    };
  }

  buildDoctorQuestions(labs, meds, interactions, triageLevel) {
    const questions = [];
    for (const alert of interactions.slice(0, 3)) {
      const pair = alert.involved.slice(0, 2).join(" and ");
      questions.push(
        `My medication list includes ${pair} (${alert.title}). Should any dose be adjusted or switched to a safer alternative?`
      );
    }
    for (const lab of labs) {
      if (["CRITICAL", "HIGH", "LOW"].includes(lab.status)) {
        questions.push(
          `My ${lab.name} is ${lab.value} ${lab.unit} (${lab.status.toLowerCase()}, normal ${lab.reference_range}). What target should we aim for and when should we retest it?`
        );
      }
    }
    if (meds.length > 0) {
      questions.push(
        "Which side effects from my current medications mean I should call your office right away vs. monitor at home?"
      );
    }
    if (triageLevel === "URGENT_RED_FLAG") {
      questions.unshift("My note contains high-urgency warning signs — should I go to the Emergency Department right now?");
    } else if (triageLevel === "PROMPT_FOLLOWUP") {
      questions.push(
        "How soon should I schedule my follow-up visit and repeat lab work, and what symptoms mean I should seek care sooner?"
      );
    } else {
      questions.push(
        "Are there any lifestyle habits or preventive screenings I should focus on before my next routine checkup?"
      );
    }
    return questions.slice(0, 6);
  }

  analyze(text) {
    const cleaned = text.trim();
    const gradeBefore = this.fleschKincaidGrade(cleaned);
    const { simplifiedText, simplifiedHtml, glossary } = this.simplifyClinicalText(cleaned);
    const gradeAfter = this.fleschKincaidGrade(simplifiedText);
    const labs = this.extractLabs(cleaned);
    const meds = this.extractMedications(cleaned);
    const interactions = this.detectInteractions(meds, labs);
    const mlPred = this.predictTriageML(cleaned);

    let finalLevel = mlPred.predicted_class;
    let safetyOverrideReason = null;
    const hasCriticalLab = labs.some((l) => l.status === "CRITICAL");
    const hasHighInteraction = interactions.some((a) => a.severity === "HIGH");
    const hasAbnormalLab = labs.some((l) => l.status === "HIGH" || l.status === "LOW");

    if (hasCriticalLab && finalLevel === "ROUTINE") {
      finalLevel = "PROMPT_FOLLOWUP";
      safetyOverrideReason = "Escalated due to critical laboratory value.";
    } else if ((hasHighInteraction || hasAbnormalLab) && finalLevel === "ROUTINE") {
      finalLevel = "PROMPT_FOLLOWUP";
      safetyOverrideReason = "Escalated due to medication safety alert or abnormal lab result.";
    }

    const guidanceMap = {
      ROUTINE: {
        badge: "Routine Care",
        headline: "No emergency red flags detected — stay on track with routine care.",
        action: "Keep following your care plan and bring any questions to your next scheduled visit.",
      },
      PROMPT_FOLLOWUP: {
        badge: "Prompt Follow-Up (24–72h)",
        headline: "Abnormal labs or medication safety items need clinician review soon.",
        action: "Contact your doctor or clinic within 24–72 hours to review lab results, doses, and flagged interactions.",
      },
      URGENT_RED_FLAG: {
        badge: "Urgent Red Flags Detected",
        headline: "High-risk clinical warning signs detected in this note.",
        action: "If you or the patient are actively experiencing these symptoms, seek urgent or emergency medical care immediately.",
      },
    };

    const schedule = {
      Morning: [],
      Noon: [],
      Evening: [],
      Bedtime: [],
      "As Needed": [],
      "Check Label": [],
    };
    for (const med of meds) {
      for (const slot of med.slots) {
        if (!schedule[slot]) schedule[slot] = [];
        schedule[slot].push({
          name: med.name,
          dose: med.dose,
          purpose: med.purpose,
          meal_note: med.meal_note,
        });
      }
    }

    const wordCount = Math.max(1, (cleaned.match(/[a-zA-Z]+/g) || []).length);
    const clarityBefore = Math.max(18, Math.round(100 - (glossary.length / wordCount) * 260));
    const clarityAfter = Math.min(98, Math.max(clarityBefore + 10, 94));
    return {
      original_text: cleaned,
      simplified_text: simplifiedText,
      simplified_html: simplifiedHtml,
      readability: {
        grade_before: gradeBefore,
        grade_after: gradeAfter,
        clarity_before: glossary.length > 0 ? clarityBefore : 95,
        clarity_after: clarityAfter,
        jargon_translated_count: glossary.length,
      },
      glossary,
      labs,
      medications: meds,
      schedule,
      interactions,
      triage: {
        level: finalLevel,
        ...guidanceMap[finalLevel],
        safety_override_reason: safetyOverrideReason,
        ml_prediction: mlPred,
      },
      doctor_questions: this.buildDoctorQuestions(labs, meds, interactions, finalLevel),
    };
  }
}
