import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    audio_sequences = [elem["labels"] for elem in dataset_items]

    result_batch = {
        "data_object": pad_sequence(
            audio_sequences,
            batch_first=True,
            padding_value=0,
        ),
        "labels": pad_sequence(audio_sequences, batch_first=True),
        "audio_lengths": torch.tensor([audio.size(-1) for audio in audio_sequences]),
    }

    return result_batch
