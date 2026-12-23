# Evaluation protocol

- **Question:** does fine-tuning change perceived naturalness and tone accuracy?
- **Material:** `test` split sentences only (never used for training), from everyday speech, not from Bible text.
- **Listeners:** 5 to 10 native Kabiyè speakers, headphones, not told which system is which.
- **Task:** write what you hear, then rate naturalness and tones from 1 to 5.
- **Analysis:** paired difference per sentence, 95 % bootstrap interval over sentences. This does not model listener variance, so report the number of listeners.
- **Transcriptions:** review by hand and report frequent errors.
- Fix the number of training epochs **before** looking at test audio.
