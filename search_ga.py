import argparse
import multiprocessing as mp
import queue
import signal
import time
import random
import traceback
import numpy as np
import torch
from torchvision.transforms.functional import to_tensor
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

from diffusers import StableDiffusionPipeline
from DeepCache import DeepCacheSDHelper

def set_random_seed(seed):
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def generate_image(pipe, helper, prompt, seed, num_inference_steps, interval_seq=None):
    set_random_seed(seed)
    
    if interval_seq is not None:
        helper.set_params(interval_seq=interval_seq, cache_branch_id=0)
        helper.enable()
        
    image = pipe(
        prompt, 
        num_inference_steps=num_inference_steps,
        output_type='pt'
    ).images[0]
    
    if interval_seq is not None:
        helper.disable()
        
    return image

def compute_fitness(image, baseline_image, interval_seq, num_inference_steps, alpha=100.0):
    # Mean Squared Error
    mse = F.mse_loss(image, baseline_image).item()
    
    # We want to minimize MSE and minimize number of evaluations.
    # We maximize fitness. 
    eval_ratio = len(interval_seq) / float(num_inference_steps)
    
    # fitness = - MSE * Alpha - eval_ratio. 
    fitness = - (mse * alpha) - eval_ratio
    return fitness, mse, eval_ratio

def create_individual(num_steps):
    # Probability of evaluate = 0.5
    ind = [i for i in range(num_steps) if random.random() > 0.5 or i == 0]
    return ind

def crossover(parent1, parent2, num_steps):
    # Phase-Aware Crossover (Diffusion specific)
    # The diffusion process has distinct phases (e.g., semantic formation vs detail refinement)
    # We pick a random split point and swap entire phases rather than uniform random points.
    split_point = random.randint(1, num_steps - 1)
    
    child = []
    for i in range(num_steps):
        if i < split_point:
            if i in parent1: child.append(i)
        else:
            if i in parent2: child.append(i)
            
    # Ensure 0 is always evaluated
    if 0 not in child:
        child.insert(0, 0)
    return sorted(list(set(child)))

def mutate(individual, num_steps, mutation_rate=0.1):
    # Block & Adaptive Mutation (Diffusion specific)
    # We mutate contiguous blocks instead of single points, since feature maps 
    # change smoothly over neighboring timesteps.
    child = set(individual)
    
    if random.random() < 0.5:
        # Standard point mutation
        for i in range(1, num_steps):  # skip step 0
            if random.random() < mutation_rate:
                if i in child:
                    child.remove(i)
                else:
                    child.add(i)
    else:
        # Block mutation (flip a block)
        block_size = random.randint(2, 4)
        start_idx = random.randint(1, max(1, num_steps - block_size))
        for i in range(start_idx, start_idx + block_size):
            # Slightly higher mutation rate inside the targeted block
            if random.random() < mutation_rate * 2: 
                if i in child:
                    child.remove(i)
                else:
                    child.add(i)
                    
    if 0 not in child:
        child.add(0)
    return sorted(list(child))


def _gpu_worker(gpu_id, prompts, seed, steps, command_queue, result_queue, shutdown_event):
    try:
        torch.cuda.set_device(gpu_id)
        pipe = StableDiffusionPipeline.from_pretrained(
            'runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16
        ).to(f"cuda:{gpu_id}")
        pipe.set_progress_bar_config(disable=True)
        helper = DeepCacheSDHelper(pipe=pipe)

        baseline_images = []
        for prompt in prompts:
            if shutdown_event.is_set():
                return
            with torch.inference_mode():
                image = generate_image(pipe, helper, prompt, seed, steps)
            baseline_images.append(image.detach().cpu())
        result_queue.put(("ready", None, gpu_id, baseline_images[0]))
    except BaseException:
        result_queue.put(("error", None, gpu_id, traceback.format_exc()))
        return

    while True:
        task = command_queue.get()
        if task is None:
            return

        task_id, operation, payload = task
        try:
            if operation == "evaluate":
                interval_seq = payload
                ssim_sum = 0.0
                psnr_sum = 0.0
                for prompt, baseline in zip(prompts, baseline_images):
                    if shutdown_event.is_set():
                        return
                    with torch.inference_mode():
                        image = generate_image(
                            pipe, helper, prompt, seed, steps,
                            interval_seq=interval_seq,
                        )
                    image = image.detach().cpu()
                    mse = F.mse_loss(image, baseline).item()
                    psnr_sum += 100.0 if mse == 0 else -10.0 * np.log10(mse)
                    ssim_sum += ssim_fn(
                        baseline.float().numpy(), image.float().numpy(),
                        data_range=1.0, channel_axis=0,
                    )
                result_queue.put(("result", task_id, gpu_id,
                                  (ssim_sum, psnr_sum, len(prompts))))
            elif operation == "render":
                with torch.inference_mode():
                    image = generate_image(
                        pipe, helper, prompts[0], seed, steps,
                        interval_seq=payload,
                    )
                result_queue.put(("result", task_id, gpu_id, image.detach().cpu()))
            else:
                raise ValueError(f"Unknown worker operation: {operation}")
        except BaseException:
            result_queue.put(("error", task_id, gpu_id, traceback.format_exc()))
            return


class MultiGpuEvaluator:
    def __init__(self, gpu_ids, prompts, seed, steps):
        self.context = mp.get_context("spawn")
        self.gpu_ids = gpu_ids
        self.result_queue = self.context.Queue()
        self.shutdown_event = self.context.Event()
        self.command_queues = []
        self.processes = []
        self.next_task_id = 0
        shards = [prompts[index::len(gpu_ids)] for index in range(len(gpu_ids))]

        try:
            for gpu_id, shard in zip(gpu_ids, shards):
                command_queue = self.context.Queue()
                process = self.context.Process(
                    target=_gpu_worker,
                    args=(gpu_id, shard, seed, steps, command_queue,
                          self.result_queue, self.shutdown_event),
                )
                process.start()
                self.command_queues.append(command_queue)
                self.processes.append(process)

            ready = self._collect("ready", None, len(self.processes))
            self.baseline_image = ready[gpu_ids[0]]
        except BaseException:
            self.close()
            raise

    def _collect(self, expected_status, task_id, expected_count):
        received = {}
        while len(received) < expected_count:
            try:
                status, received_task_id, gpu_id, payload = self.result_queue.get(timeout=1)
            except queue.Empty:
                exited = [
                    (gpu_id, process)
                    for gpu_id, process in zip(self.gpu_ids, self.processes)
                    if process.exitcode is not None
                ]
                if exited:
                    details = []
                    for gpu_id, process in exited:
                        exitcode = process.exitcode
                        if exitcode is not None and exitcode < 0:
                            reason = signal.Signals(-exitcode).name
                        else:
                            reason = f"exit code {exitcode}"
                        details.append(f"GPU {gpu_id} (PID {process.pid}): {reason}")
                    raise RuntimeError(
                        "GPU worker exited before returning a result: "
                        + "; ".join(details)
                    )
                continue

            if status == "error":
                raise RuntimeError(f"GPU {gpu_id} worker failed:\n{payload}")
            if status != expected_status or received_task_id != task_id:
                raise RuntimeError("Received an unexpected response from a GPU worker")
            received[gpu_id] = payload
        return received

    def evaluate(self, interval_seq):
        task_id = self.next_task_id
        self.next_task_id += 1
        for command_queue in self.command_queues:
            command_queue.put((task_id, "evaluate", interval_seq))
        partials = self._collect("result", task_id, len(self.processes))
        total_count = sum(partial[2] for partial in partials.values())
        ssim = sum(partial[0] for partial in partials.values()) / total_count
        psnr = sum(partial[1] for partial in partials.values()) / total_count
        return ssim, psnr

    def render_best(self, interval_seq):
        task_id = self.next_task_id
        self.next_task_id += 1
        self.command_queues[0].put((task_id, "render", interval_seq))
        return self._collect("result", task_id, 1)[self.gpu_ids[0]]

    def close(self):
        self.shutdown_event.set()
        for command_queue, process in zip(self.command_queues, self.processes):
            if process.is_alive():
                command_queue.put(None)
        for process in self.processes:
            process.join(timeout=60)
            if process.is_alive():
                process.terminate()
                process.join()
        for command_queue in self.command_queues:
            command_queue.close()
            command_queue.join_thread()
        self.result_queue.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default='a photo of an astronaut on a moon')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--pop_size", type=int, default=10, help="Population size per island")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--num_islands", type=int, default=3, help="Number of independent islands")
    parser.add_argument("--migration_interval", type=int, default=2, help="Generations between migrations")
    parser.add_argument("--migration_size", type=int, default=1, help="Number of individuals to migrate")
    parser.add_argument("--weight_ssim", type=float, default=100.0, help="Weight for SSIM reward")
    parser.add_argument("--weight_psnr", type=float, default=1.0, help="Weight for PSNR reward")
    parser.add_argument("--weight_eval", type=float, default=10.0, help="Weight for eval ratio penalty")
    parser.add_argument(
        "--gpus", type=str, default="0",
        help="Comma-separated logical CUDA device IDs (after CUDA_VISIBLE_DEVICES), e.g. 0,1",
    )
    parser.add_argument("--dataset", type=str, default=None, choices=[None, 'coco2017', 'parti'], help="Dataset to evaluate on")
    parser.add_argument("--num_prompts", type=int, default=4, help="Number of prompts to evaluate from dataset")
    parser.add_argument("--eval_coco", action="store_true", help="Automatically run full evaluation and clip score after GA")
    parser.add_argument("--eval_prompts", type=int, default=500, help="Number of COCO prompts for post-search evaluation")
    parser.add_argument("--eval_fid", action="store_true", help="Automatically run FID evaluation using calculate_fid_coco.py after GA")
    parser.add_argument("--fid_images", type=int, default=1000, help="Number of images for FID evaluation")
    args = parser.parse_args()

    if args.dataset == 'coco2017':
        print("Loading COCO dataset...")
        from datasets import load_dataset
        dataset = load_dataset("phiyodr/coco2017")
        all_prompts = [{"Prompt": sample['captions'][0]} for sample in dataset['validation']]
        prompts = [p["Prompt"] for p in all_prompts[:args.num_prompts]]
    elif args.dataset == 'parti':
        print("Loading Parti dataset...")
        from datasets import load_dataset
        dataset = load_dataset("nateraw/parti-prompts", split="train")
        prompts = [sample['Prompt'] for sample in dataset][:args.num_prompts]
    else:
        prompts = [args.prompt]

    if not prompts:
        raise ValueError("At least one prompt is required")
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    if args.pop_size < 1 or args.num_islands < 1:
        raise ValueError("--pop_size and --num_islands must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stable Diffusion search")
    try:
        gpu_ids = [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("--gpus must be comma-separated integer device IDs") from exc
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpus must contain at least one unique device ID")
    visible_gpu_count = torch.cuda.device_count()
    if any(gpu_id < 0 or gpu_id >= visible_gpu_count for gpu_id in gpu_ids):
        raise ValueError(
            f"GPU IDs must be between 0 and {visible_gpu_count - 1}; "
            "IDs are relative to CUDA_VISIBLE_DEVICES"
        )
    gpu_ids = gpu_ids[:len(prompts)]

    random.seed(args.seed)
    np.random.seed(args.seed)
    print(f"Starting {len(gpu_ids)} GPU worker(s) on logical device(s) {gpu_ids}...")
    evaluator = MultiGpuEvaluator(gpu_ids, prompts, args.seed, args.steps)
    best_overall_individual = None
    best_overall_fitness = -float('inf')
    best_overall_ssim = None
    best_overall_psnr = None
    best_overall_evals = None

    try:
        islands = [
            [create_individual(args.steps) for _ in range(args.pop_size)]
            for _ in range(args.num_islands)
        ]

        for gen in range(args.generations):
            print(f"\n--- Generation {gen + 1}/{args.generations} ---")
            evaluated_populations = [list(population) for population in islands]
            all_island_fitnesses = []

            for island_idx, population in enumerate(evaluated_populations):
                print(f"\nEvaluating Island {island_idx + 1}/{args.num_islands}...")
                fitness_scores = []
                for individual_idx, individual in enumerate(population):
                    avg_ssim, avg_psnr = evaluator.evaluate(individual)
                    eval_ratio = len(individual) / float(args.steps)
                    fitness = (
                        avg_ssim * args.weight_ssim
                        + avg_psnr * args.weight_psnr
                        - eval_ratio * args.weight_eval
                    )
                    fitness_scores.append(fitness)
                    print(
                        f"Island {island_idx + 1} - Ind {individual_idx}: "
                        f"fitness={fitness:.4f}, SSIM={avg_ssim:.4f}, "
                        f"PSNR={avg_psnr:.2f}, Evals={len(individual)}/{args.steps}"
                    )

                    if fitness > best_overall_fitness:
                        best_overall_fitness = fitness
                        best_overall_individual = list(individual)
                        best_overall_ssim = avg_ssim
                        best_overall_psnr = avg_psnr
                        best_overall_evals = len(individual)

                all_island_fitnesses.append(fitness_scores)

            next_islands = []
            for population, fitness_scores in zip(evaluated_populations, all_island_fitnesses):
                sorted_indices = np.argsort(fitness_scores)[::-1]
                new_population = [population[sorted_indices[0]]]
                if args.pop_size > 1:
                    new_population.append(population[sorted_indices[1]])

                while len(new_population) < args.pop_size:
                    first = random.randrange(args.pop_size)
                    second = random.randrange(args.pop_size)
                    parent1 = population[
                        first if fitness_scores[first] > fitness_scores[second] else second
                    ]
                    first = random.randrange(args.pop_size)
                    second = random.randrange(args.pop_size)
                    parent2 = population[
                        first if fitness_scores[first] > fitness_scores[second] else second
                    ]
                    child = crossover(parent1, parent2, args.steps)
                    new_population.append(mutate(child, args.steps, mutation_rate=0.1))
                next_islands.append(new_population)

            if (gen > 0 and args.migration_interval > 0
                    and (gen + 1) % args.migration_interval == 0
                    and args.num_islands > 1):
                print("\n--- Migration Triggered ---")
                migration_size = min(args.migration_size, args.pop_size)
                migrants = []
                for population, fitness_scores in zip(evaluated_populations, all_island_fitnesses):
                    best_indices = np.argsort(fitness_scores)[::-1][:migration_size]
                    migrants.append([population[index] for index in best_indices])

                for island_idx in range(args.num_islands):
                    target_idx = (island_idx + 1) % args.num_islands
                    worst_indices = np.argsort(all_island_fitnesses[target_idx])[:migration_size]
                    for migrant_idx, replace_idx in enumerate(worst_indices):
                        next_islands[target_idx][replace_idx] = migrants[island_idx][migrant_idx]
                print(
                    f"Migrated {migration_size} individual(s) between "
                    "sub-populations (Ring Topology)."
                )

            islands = next_islands

        print("\n--- GA Search Complete ---")
        print(f"Best Cache Schedule (Evaluation Steps): {best_overall_individual}")
        print(f"Total Evaluations: {best_overall_evals}/{args.steps}")
        print(f"SSIM against Baseline: {best_overall_ssim:.4f}")
        print(f"PSNR against Baseline: {best_overall_psnr:.2f} dB")
        print(f"Fitness Score: {best_overall_fitness:.4f}")

        from torchvision.utils import save_image
        image = evaluator.render_best(best_overall_individual)
        save_image(image, "best_ga_schedule.png")
        save_image(evaluator.baseline_image, "baseline.png")
    finally:
        evaluator.close()
    
    if args.eval_coco:
        print("\n--- Running Automatic COCO Evaluation ---")
        import subprocess
        import os
        import glob
        
        # 1. Format sequence
        seq_str = ",".join(map(str, best_overall_individual))
        
        # 2. Run generate.py
        gen_cmd = [
            "python", "experiments/generate.py",
            "--dataset", args.dataset,
            "--steps", str(args.steps),
            "--batch_size", "4",
            "--layer", "0",
            "--block", "0",
            "--interval_seq", seq_str,
            "--num_prompts", str(args.eval_prompts)
        ]
        print(f"Running: {' '.join(gen_cmd)}")
        try:
            subprocess.run(gen_cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Generation failed: {e}")
            return
            
        # 3. Find newest generated .pt file
        pt_files = glob.glob(f"{args.dataset}_ckpt/images-ga-sequence-time-*.pt")
        if not pt_files:
            print(f"Could not find generated .pt file in {args.dataset}_ckpt/ directory.")
            return
            
        newest_pt = max(pt_files, key=os.path.getctime)
        print(f"Found generation output: {newest_pt}")
        
        # 4. Run clip score
        clip_cmd = ["python", "experiments/clip_score.py", newest_pt]
        print(f"Running: {' '.join(clip_cmd)}")
        subprocess.run(clip_cmd)

    if args.eval_fid:
        print("\n--- Running Automatic FID Evaluation ---")
        import subprocess
        
        seq_str = ",".join(map(str, best_overall_individual))
        
        fid_cmd = [
            "python", "/data1/deepanshi/calculate_fid_coco.py",
            "--dataset", args.dataset,
            "--num_images", str(args.fid_images),
            "--interval_seq", seq_str,
            "--steps", str(args.steps)
        ]
        
        print(f"Running: {' '.join(fid_cmd)}")
        try:
            subprocess.run(fid_cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"FID Evaluation failed: {e}")

if __name__ == "__main__":
    main()
