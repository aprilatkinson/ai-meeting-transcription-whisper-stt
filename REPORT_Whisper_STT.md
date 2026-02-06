Whisper STT Implementation Report
1. Overview

This project implements a speech-to-text (STT) transcription pipeline using the OpenAI Whisper transcription API. The goal was to convert meeting audio recordings into searchable text while providing timestamps for easier navigation and reference.

The system was designed to:

Transcribe meeting audio into text

Handle long recordings through audio chunking

Generate timestamps for each segment

Compare guided (prompted) and unguided transcription approaches

Export results into multiple readable formats (TXT, JSON, and SRT)

This implementation reflects common real-world requirements for meeting transcription systems used in business environments.

2. Differences Between Prompted and Unprompted Transcriptions

Two transcription approaches were tested:

Unguided Transcription

The unguided transcription was performed without any contextual input. The model produced generally accurate speech recognition but showed inconsistencies in uncommon or domain-specific terminology. For example, the phrase “witching wells” was sometimes interpreted as phonetically similar expressions such as “which is wows.”

This demonstrates that without context, speech-to-text models rely primarily on phonetic probability.

Guided Transcription

The guided transcription included a prompt describing the context of the recording and expected terminology. This improved transcription accuracy for domain-specific words and conversational phrasing. Terms such as “witched” and “witching wells” were transcribed more consistently and naturally.

Overall, guided transcription improved semantic accuracy while maintaining similar overall transcription quality.

3. Benefits of Chunking for Long Audio Recordings

Chunking was implemented to split long audio recordings into smaller segments before transcription. This provided several advantages:

Enabled processing of long recordings that may exceed API limits

Reduced risk of failure when handling large audio files

Allowed timestamp generation through chunk offsets

Improved reliability and scalability of the transcription pipeline

Chunking is a common production approach for processing multi-hour meetings or recordings and allows future optimization such as parallel processing.

4. Challenges Encountered

Several challenges were encountered during implementation:

Python 3.13 compatibility issues with pydub required creating a Python 3.11 environment due to removal of the audioop module.

ffmpeg and ffprobe needed to be installed and correctly configured within the active environment for audio processing.

The transcription API did not return segment-level timestamps in the selected response format, requiring manual timestamp generation based on chunk offsets.

Managing environment setup and dependencies was necessary to ensure reproducibility of results.

These challenges reflect common setup issues when integrating audio processing pipelines with AI APIs.

5. Recommendations for Improving Accuracy

The following improvements could further enhance transcription accuracy and usability:

Providing domain-specific prompts or vocabulary lists for technical meetings

Introducing slight overlap between audio chunks to prevent sentence cuts

Applying post-processing for punctuation and formatting consistency

Using audio preprocessing such as noise reduction and normalization

Integrating speaker diarization to identify individual speakers automatically

6. Conclusion

The implemented system successfully demonstrates a scalable speech-to-text workflow suitable for meeting transcription scenarios. The comparison between guided and unguided transcription highlights the importance of contextual prompting in improving accuracy.

The final solution produces structured, timestamped, and exportable transcripts that can be used for search, accessibility, or documentation purposes in real-world applications.

