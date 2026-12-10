from datatrove.executor.local import LocalPipelineExecutor
from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import (
    MinhashConfig,
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
)
from datatrove.pipeline.readers import JsonlReader, HuggingFaceDatasetReader
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.hashing import HashConfig
from datatrove.utils.typeshelper import Languages
import argparse
import gc

def main(args):
    """
        we first ran the following pipeline for each dump
    """
    DUMP_TO_PROCESS = "out"  # example
    MAIN_OUTPUT_PATH = args.output
    FILTERING_OUTPUT_PATH = f"{MAIN_OUTPUT_PATH}/base_processing"

    main_processing_executor = LocalPipelineExecutor(
        pipeline=[
            HuggingFaceDatasetReader(
            # 指定使用 huggingface Dataset 数据集格式
            dataset="arrow",  
            dataset_options={
                "data_files": args.input,
                "split": "train",
            },
            streaming=False,   # 根据需要启用流式加载
            limit=-1,          # 设置处理的文档数量限制
            skip=0,            # 设置跳过的文档数量
            batch_size=10000,   # 设置批处理大小
            doc_progress=True,  # 启用文档处理进度条
            text_key=args.text_field,    # 指定文本数据的 key
            id_key="id",        # 指定 ID 数据的 key
            default_metadata={"dump": DUMP_TO_PROCESS},  # 设置默认的元数据
            shuffle_files=False,  # 启用文件顺序打乱（根据需要）
            ),
            # URLFilter(exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/1_url/{DUMP_TO_PROCESS}")), # 过滤document中metadata自带url是否违禁，slimpajama已完成
            # Trafilatura(favour_precision=True),
            # LanguageFilter(
            #     exclusion_writer=JsonlWriter(
            #         f"{FILTERING_OUTPUT_PATH}/2_non_english/",
            #         output_filename="${language}/" + DUMP_TO_PROCESS + "/${rank}.jsonl.gz",
            #         # folder structure: language/dump/file
            #     )
            # ),
            # GopherRepetitionFilter(
            #     exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/3_gopher_rep/{DUMP_TO_PROCESS}")
            # ),
            # GopherQualityFilter(
            #     exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/4_gopher_qual/{DUMP_TO_PROCESS}")
            # ),
            # C4QualityFilter(
            #     filter_no_terminal_punct=False,
            #     exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/5_c4/{DUMP_TO_PROCESS}"),
            # ),
            # FineWebQualityFilter(
            #     exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/6_fineweb_qual/{DUMP_TO_PROCESS}")
            # ),
            JsonlWriter(f"{FILTERING_OUTPUT_PATH}/output/{DUMP_TO_PROCESS}"),
        ],
        tasks=args.num_workers, 
        logging_dir=f"{MAIN_OUTPUT_PATH}/logs/base_processing/{DUMP_TO_PROCESS}",
        randomize_start_duration=180,  # 不同任务的启动延迟，防止瞬时高并发
        workers=args.num_workers,   # 根据需要设置并行任务数
    )
    main_processing_executor.run()

    # you can also change ngrams or the number of buckets and their size here
    minhash_config = MinhashConfig(
        hash_config=HashConfig(precision=128),
        num_buckets=20,
        hashes_per_bucket=12,
    )  # better precision -> fewer false positives (collisions)

    S3_MINHASH_BASE_PATH = f"{MAIN_OUTPUT_PATH}/minhash"

    S3_LOGS_FOLDER = f"{MAIN_OUTPUT_PATH}/ogs/minhash"
    LOCAL_LOGS_FOLDER = "logs/minhash"

    TOTAL_TASKS = args.num_workers

    # this is the original data that we want to deduplicate
    INPUT_READER = JsonlReader(f"{FILTERING_OUTPUT_PATH}/output/{DUMP_TO_PROCESS}")

    # stage 1 computes minhash signatures for each task (each task gets a set of files)
    stage1 = LocalPipelineExecutor(
        # job_name="mh1",
        pipeline=[
            INPUT_READER,
            MinhashDedupSignature(
                output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/signatures", config=minhash_config, language=Languages.english
            ),
        ],
        tasks=TOTAL_TASKS,
        # time="5:00:00",
        # partition="hopper-cpu",
        logging_dir=f"{S3_LOGS_FOLDER}/signatures",
        # slurm_logs_folder=f"{LOCAL_LOGS_FOLDER}/signatures/slurm_logs",
        # qos="high",
        workers=args.num_workers,   # 根据需要设置并行任务数
    )

    # stage 2 finds matches between signatures in each bucket
    stage2 = LocalPipelineExecutor(
        # job_name="mh2",
        pipeline=[
            MinhashDedupBuckets(
                input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/signatures",
                output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/buckets",
                config=minhash_config,
            ),
        ],
        tasks=minhash_config.num_buckets,
        # time="90:00:00",
        # partition="hopper-prod",
        logging_dir=f"{S3_LOGS_FOLDER}/buckets",
        depends=stage1,
        # slurm_logs_folder=f"{LOCAL_LOGS_FOLDER}/buckets/slurm_logs",
        # qos="high",
        workers=args.num_workers,   # 根据需要设置并行任务数
    )

    # stage 3 creates clusters of duplicates using the results from all buckets
    stage3 = LocalPipelineExecutor(
        # job_name="mh3",
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/buckets",
                output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/remove_ids",
                config=minhash_config,
            ),
        ],
        tasks=1,
        # time="90:00:00",
        # partition="hopper-prod",
        logging_dir=f"{S3_LOGS_FOLDER}/clusters",
        # mem_per_cpu_gb=70,
        # cpus_per_task=2,
        depends=stage2,
        # slurm_logs_folder=f"{LOCAL_LOGS_FOLDER}/clusters/slurm_logs",
        workers=args.num_workers,   # 根据需要设置并行任务数
    )

    # stage 4 reads the original input data and removes all but 1 sample per duplicate cluster
    # the data must match exactly stage 1, so number of tasks and the input source must be the same
    stage4 = LocalPipelineExecutor(
        # job_name="mh4",
        pipeline=[
            INPUT_READER,
            TokensCounter(tokenizer_name_or_path=args.tokenizer),  # nice way to see how many tokens we had before and after deduplication
            MinhashDedupFilter(
                input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/remove_ids",
                exclusion_writer=JsonlWriter(f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/removed"),
            ),
            JsonlWriter(output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/deduplicated_output"),
        ],
        tasks=TOTAL_TASKS,
        # time="50:00:00",
        # partition="hopper-cpu",
        logging_dir=f"{S3_LOGS_FOLDER}/filter",
        depends=stage3,
        # slurm_logs_folder=f"{LOCAL_LOGS_FOLDER}/filter/slurm_logs",
        workers=args.num_workers,  # 根据需要设置并行任务数
    )


    stage4.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, nargs="+", help="Path to the input datasets.")
    parser.add_argument("--output", type=str, help="Path to the output dataset.")
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="Tokenizer.")
    parser.add_argument("--num_workers", type=int, default=None, help="Workers.")
    parser.add_argument('--text_field', type=str, default='text', help='Filed name of text to be processed')
    args = parser.parse_args()
    main(args)