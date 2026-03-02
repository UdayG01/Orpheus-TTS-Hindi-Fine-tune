from datasets import load_dataset, DatasetDict, Audio

# Load Hindi subset
ds = load_dataset("ai4bharat/Rasa", "Hindi")

# Check sampling rate
# sample_rate = ds["train"][0]["audio"]["sampling_rate"]
# print("Sampling rate:", sample_rate)

# The statement ds["train"][0]["audio"]["sampling_rate"] required torchcodec which was producing errors in Windows, hence I am casting to 24kHz without checking - the safer way.
if True:
    print("Casting to 24kHz...")
    ds = ds.cast_column("audio", Audio(sampling_rate=24000))
else:
    print("Already 24kHz. No casting required.")

# Convert to Orpheus Unsloth format
def to_orpheus_format(dataset):
    return dataset.remove_columns(
        [col for col in dataset.column_names if col not in ["text", "audio"]]
    )

final_dataset = DatasetDict({
    "train": to_orpheus_format(ds["train"]),
    "test": to_orpheus_format(ds["test"])
})

# Push to HF
final_dataset.push_to_hub("UdayG01/hindi-tts-dataset")