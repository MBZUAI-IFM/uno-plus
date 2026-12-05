from typing import Dict, List

from xllm.eval.utils import exact_match_score, f1_score, normalize_answer
from xllm.eval.task.base import GenerationTask, Example

# COQA example
# {
#    "context": "Once upon a time, in a barn near a farm house, there lived a little white kitten named Cotton. Cotton lived high up in a nice warm place above the barn where all of the farmer's horses slept. But Cotton wasn't alone in her little home above the barn, oh no. She shared her hay bed with her mommy and 5 other sisters. All of her sisters were cute and fluffy, like Cotton. But she was the only white one in the bunch. The rest of her sisters were all orange with beautiful white tiger stripes like Cotton's mommy. Being different made Cotton quite sad. She often wished she looked like the rest of her family. So one day, when Cotton found a can of the old farmer's orange paint, she used it to paint herself like them. When her mommy and sisters found her they started laughing. \n\n\"What are you doing, Cotton?!\" \n\n\"I only wanted to be more like you\". \n\nCotton's mommy rubbed her face on Cotton's and said \"Oh Cotton, but your fur is so pretty and special, like you. We would never want you to be any other way\". And with that, Cotton's mommy picked her up and dropped her into a big bucket of water. When Cotton came out she was herself again. Her sisters licked her face until Cotton's fur was all all dry. \n\n\"Don't ever do that again, Cotton!\" they all cried. \"Next time you might mess up that pretty white fur of yours and we wouldn't want that!\" \n\nThen Cotton thought, \"I change my mind. I like being special\".\n\nQuestion: What color was Cotton? Answer: white\n\nQuestion: Where did she live? Answer: in a barn\n\nQuestion: Did she live alone? Answer: no\n\nQuestion: Who did she live with? Answer: with her mommy and 5 sisters\n\nQuestion: What color were her sisters? Answer: orange and white\n\nQuestion: Was Cotton happy that she looked different than the rest of her family? Answer: no\n\nQuestion: What did she do to try to make herself the same color as her sisters? Answer: she painted herself\n\nQuestion: Whose paint was it? Answer: the farmer\n\nQuestion: What did Cotton's mother and siblings do when they saw her painted orange? Answer: they started laughing\n\nQuestion: Where did Cotton's mother put her to clean the paint off? Answer:",
#    "answers": [
#        "a bucket of water",
#        "dropped her into a big bucket of water",
#        "into a big bucket of water",
#        "a big bucket of water",
#    ],
# }


class COQATask(GenerationTask):
    dataset_dirs = ["coqa"]
    metrics = ["em", "f1", "nll"]
    n_fewshot = 0
    fewshot_strategy = "first"
    sep = "\n"
    train_file = ""
    eval_file = "valid_small.jsonl"
    prompt_format = "{context}"
    max_text_len = 1024
    max_gen_len = 32

    def textify_example(self, example: Example) -> str:
        context = self.get_prompt(example)
        answer = self.get_target(example)
        return f"{context} {answer}"

    def get_answers(self, example: Example) -> List[str]:
        return example["answers"]

    def get_prompt(self, example: Example) -> str:
        return example["context"]

    def get_target(self, example: Example) -> str:
        answers = example["answers"]
        target = answers[0]
        return target

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        generation = generation.split("\n")[0]
        return generation

    def evaluate(self, prediction: str, example: Example) -> Dict[str, float]:
        ground_truths = example["answers"]
        sample_metrics = {
            "em": 100 * exact_match_score(prediction, ground_truths, normalize_answer),
            "f1": 100 * f1_score(prediction, ground_truths, normalize_answer),
        }
        return sample_metrics
