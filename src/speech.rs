//! Local signal handling and optional formatting, scoped to one utterance.

// Online capitalizes the first word. Never turn a prefix, question or
// substring into an instruction. The host alone decides what to execute.
pub(super) fn is_isolated_stop(word: &str) -> bool {
    matches!(word, "Стоп" | "стоп" | "СТОП" | "Stop" | "stop" | "STOP")
}

/// A stable gain avoids modulating individual syllables. At the first
/// ordinary-level block, disable it for the rest of this request.
#[derive(Default)]
pub(super) struct QuietGain {
    normal_level: bool,
}

impl QuietGain {
    pub fn block(&mut self, pcm: &[i16]) -> f32 {
        if self.normal_level {
            return 1.0;
        }
        let peak = pcm.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        if peak >= 512 {
            self.normal_level = true;
            return 1.0;
        }
        if peak == 0 { 1.0 } else { 2.0 }
    }
}

// Only standalone, unambiguous quantities. Never rewrite arbitrary dictation,
// decimals, ordinals, minus signs, identifiers, or times such as 10:15.
fn number(word: &str) -> Option<u32> {
    const SMALL: [&str; 20] = [
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    ];
    const TENS: [&str; 8] = [
        "двадцать",
        "тридцать",
        "сорок",
        "пятьдесят",
        "шестьдесят",
        "семьдесят",
        "восемьдесят",
        "девяносто",
    ];
    match word {
        "одна" | "одно" => Some(1),
        "две" => Some(2),
        _ => SMALL
            .iter()
            .position(|&v| v == word)
            .map(|x| x as u32)
            .or_else(|| {
                TENS.iter()
                    .position(|&v| v == word)
                    .map(|x| (x as u32 + 2) * 10)
            }),
    }
}

fn unit(word: &str) -> Option<&'static str> {
    Some(match word {
        "секунда" | "секунду" | "секунды" | "секунд" => "с",
        "минута" | "минуту" | "минуты" | "минут" => "мин",
        "час" | "часа" | "часов" => "ч",
        "метр" | "метра" | "метров" => "м",
        "километр" | "километра" | "километров" => "км",
        "килограмм" | "килограмма" | "килограммов" => "кг",
        "грамм" | "грамма" | "граммов" => "г",
        "процент" | "процента" | "процентов" => "%",
        _ => return None,
    })
}

pub(super) fn normalize(text: &str) -> String {
    let parts: Vec<_> = text.split_whitespace().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < parts.len() {
        if i != 0 {
            out.push(' ');
        }
        let word = parts[i];
        let mut count = 1;
        let mut value = number(&word.to_lowercase());
        if let Some(tens @ 20..) = value
            && let Some(ones @ 1..=9) = parts.get(i + 1).and_then(|v| number(&v.to_lowercase()))
        {
            value = Some(tens + ones);
            count += 1;
        }
        let digits = word.bytes().all(|v| v.is_ascii_digit());
        let compound = i > 0
            && (number(&parts[i - 1].to_lowercase()).is_some()
                || matches!(
                    parts[i - 1].to_lowercase().as_str(),
                    "сто"
                        | "двести"
                        | "триста"
                        | "четыреста"
                        | "пятьсот"
                        | "шестьсот"
                        | "семьсот"
                        | "восемьсот"
                        | "девятьсот"
                        | "тысяча"
                        | "тысячи"
                        | "тысяч"
                        | "целых"
                        | "точка"
                        | "запятая"
                ));
        if !compound
            && (digits || value.is_some())
            && let Some(next) = parts.get(i + count)
        {
            let token = next.trim_end_matches(['.', ',', '!', '?', ';', ':']);
            if let Some(short) = unit(&token.to_lowercase()) {
                if let Some(n) = value {
                    out.push_str(&n.to_string());
                } else {
                    out.push_str(word);
                }
                out.push(' ');
                out.push_str(short);
                out.push_str(&next[token.len()..]);
                i += count + 1;
                continue;
            }
        }
        out.push_str(word);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_complete_stop_words_are_eligible() {
        for word in ["Стоп", "стоп", "СТОП", "stop", "Stop", "STOP"] {
            assert!(is_isolated_stop(word));
        }
        for word in [
            "стопа",
            "Стоп-кадр",
            "Стоп?",
            "не стоп",
            "Стоп, продолжай",
            "stopping",
            "",
        ] {
            assert!(!is_isolated_stop(word));
        }
    }

    #[test]
    fn quantities_are_conservative() {
        assert_eq!(
            normalize("Через пятнадцать минут и пятьдесят секунд."),
            "Через 15 мин и 50 с."
        );
        assert_eq!(
            normalize("Двадцать две минуты, 005 метров!"),
            "22 мин, 005 м!"
        );
        for s in [
            "Число пятьдесят",
            "Сто пять минут",
            "Сто двадцать пять минут",
            "Иван Пятый",
            "10:15",
            "2,5 часа",
            "room15",
            "50cent",
        ] {
            assert_eq!(normalize(s), s);
        }
    }
    #[test]
    fn gain_is_bounded_and_never_clips() {
        let mut gain = QuietGain::default();
        assert_eq!(gain.block(&[0; 640]), 1.);
        assert_eq!(gain.block(&[12; 640]), 2.);
        assert_eq!(gain.block(&[40; 640]), 2.);
        assert_eq!(gain.block(&[i16::MIN; 640]), 1.);
        assert_eq!(gain.block(&[64; 640]), 1.);
    }
}
