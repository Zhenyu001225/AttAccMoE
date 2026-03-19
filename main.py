import argparse
import csv
import os
from src.system import *
from src.type import *
from src.config import *
from src.ramulator_wrapper import *

RAMULATOR = False
DETAILED_OUTPUT_COLUMNS = [
    'e2e_total_latency (ms)',
    'expert_transfer_latency (ms)',
    'expert_transfer_energy (nJ)',
    'ndp_prefill_total_latency (ms)',
    'ndp_prefill_total_energy (nJ)',
    'ndp_decoding_total_latency (ms)',
    'ndp_decoding_total_energy (nJ)',
    'ndp_prefill_expert_latency (ms)',
    'ndp_prefill_expert_energy (nJ)',
    'ndp_decoding_expert_latency (ms)',
    'ndp_decoding_expert_energy (nJ)',
    'gpu_prefill_total_latency (ms)',
    'gpu_prefill_total_energy (nJ)',
    'gpu_prefill_qkv_latency (ms)',
    'gpu_prefill_qkv_energy (nJ)',
    'gpu_prefill_proj_latency (ms)',
    'gpu_prefill_proj_energy (nJ)',
    'gpu_prefill_matmul_latency (ms)',
    'gpu_prefill_matmul_energy (nJ)',
    'gpu_prefill_softmax_latency (ms)',
    'gpu_prefill_softmax_energy (nJ)',
    'gpu_prefill_dense_ffn_latency (ms)',
    'gpu_prefill_dense_ffn_energy (nJ)',
    'gpu_prefill_moe_fc_latency (ms)',
    'gpu_prefill_moe_fc_energy (nJ)',
    'gpu_prefill_gate_latency (ms)',
    'gpu_prefill_gate_energy (nJ)',
    'gpu_prefill_aggregate_latency (ms)',
    'gpu_prefill_aggregate_energy (nJ)',
    'gpu_prefill_act_latency (ms)',
    'gpu_prefill_act_energy (nJ)',
    'gpu_prefill_norm_latency (ms)',
    'gpu_prefill_norm_energy (nJ)',
    'gpu_prefill_comm_latency (ms)',
    'gpu_prefill_comm_energy (nJ)',
    'gpu_prefill_fc_other_latency (ms)',
    'gpu_prefill_fc_other_energy (nJ)',
    'gpu_prefill_other_latency (ms)',
    'gpu_prefill_other_energy (nJ)',
    'gpu_decoding_total_latency (ms)',
    'gpu_decoding_total_energy (nJ)',
    'gpu_decoding_qkv_latency (ms)',
    'gpu_decoding_qkv_energy (nJ)',
    'gpu_decoding_proj_latency (ms)',
    'gpu_decoding_proj_energy (nJ)',
    'gpu_decoding_matmul_latency (ms)',
    'gpu_decoding_matmul_energy (nJ)',
    'gpu_decoding_softmax_latency (ms)',
    'gpu_decoding_softmax_energy (nJ)',
    'gpu_decoding_dense_ffn_latency (ms)',
    'gpu_decoding_dense_ffn_energy (nJ)',
    'gpu_decoding_moe_fc_latency (ms)',
    'gpu_decoding_moe_fc_energy (nJ)',
    'gpu_decoding_gate_latency (ms)',
    'gpu_decoding_gate_energy (nJ)',
    'gpu_decoding_aggregate_latency (ms)',
    'gpu_decoding_aggregate_energy (nJ)',
    'gpu_decoding_act_latency (ms)',
    'gpu_decoding_act_energy (nJ)',
    'gpu_decoding_norm_latency (ms)',
    'gpu_decoding_norm_energy (nJ)',
    'gpu_decoding_comm_latency (ms)',
    'gpu_decoding_comm_energy (nJ)',
    'gpu_decoding_fc_other_latency (ms)',
    'gpu_decoding_fc_other_energy (nJ)',
    'gpu_decoding_other_latency (ms)',
    'gpu_decoding_other_energy (nJ)'
]


def write_csv(logfile, perfs):
    if logfile is not None:
        firstrow = False
        if not os.path.exists(logfile):
            firstrow = True

        f = open(logfile, 'a')
        wrt = csv.writer(f)
        if firstrow:
            col_name = [
                'model', 'dtype', 'xpu', 'cap', 'bw', 'sys_opb', 'hw', 'cores',
                'pipe_level', 'is parallel', 'power constraint', 'gqa_size',
                'Lin', 'Lout', 'bs', 'required_cap', 's_flops',
                'g_flops', 's_time', 's_matmul', 's_fc', 's_comm', 's_softmax',
                's_act', 's_lnorm', 'g_time (ms)', 'g_matmul', 'g_fc', 'g_comm',
                'g_etc', 'g_qkv_time', 'g_prj_time', 'g_ff_time', 'g2g_comm',
                'c2g_comm', 'g_softmax', 'g_act', 'g_lnorm', 'g_energy (nJ)',
                'g_dram_energy', 'g_l2_energy', 'g_l1_energy', 'g_reg_energy',
                'g_alu_energy', 'g_fc_mem_energy', 'g_fc_comp_energy',
                'g_attn_mem_energy', 'g_attn_comp_energy', 'g_etc_mem_energy',
                'g_etc_comp_energy', 'g_comm_energy',
                'e2e_total_energy (nJ)'
            ]
            col_name += DETAILED_OUTPUT_COLUMNS
            wrt.writerow(col_name)

        for perf in perfs:
            detail = []
            if len(perf) >= 5:
                tag, config, time, energy, detail = perf[:5]
            else:
                tag, config, time, energy = perf
            info = tag + config + time + energy + detail
            wrt.writerow(info)
        f.close()


def run(system: System,
        batch,
        lin,
        lout,
        power_constraint=False,
        pipe=0,
        parallel=False,
        attn_on_ndp=False,
        gpu_moe_experts=-1,
        ndp_expert_wbit_budget=None,
        baseline_mode='cameo',
        monde_gpu_expert_ratio=0.06,
        hobbit_hit_rate=0.55,
        hobbit_miss_fp16_ratio=0.67,
        hobbit_miss_int4_ratio=0.30,
        hobbit_miss_skip_ratio=0.03,
        gen_weight_load_time=False,
        moe_dense_ffn_mode='auto',
        gpu_fc_ratio=1.0,
        hide_moe_pe_latency=True,
        output_file=None):
    print("---Run simple mode Batch {} Lin {} Lout {} pipe {} parall {}---".
          format(batch, lin, lout, pipe, parallel))
    assert system.model_set, "Need to SetModel"
    perfs = []
    system.simulate(batch,
                    lin,
                    lout,
                    perfs=perfs,
                    pipe=pipe,
                    parallel_ff=parallel,
                    attn_on_ndp=attn_on_ndp,
                    gpu_fc_ratio=gpu_fc_ratio,
                    gpu_moe_experts=gpu_moe_experts,
                    ndp_expert_wbit_budget=ndp_expert_wbit_budget,
                    baseline_mode=baseline_mode,
                    monde_gpu_expert_ratio=monde_gpu_expert_ratio,
                    hobbit_hit_rate=hobbit_hit_rate,
                    hobbit_miss_fp16_ratio=hobbit_miss_fp16_ratio,
                    hobbit_miss_int4_ratio=hobbit_miss_int4_ratio,
                    hobbit_miss_skip_ratio=hobbit_miss_skip_ratio,
                    enable_gen_weight_load_time=gen_weight_load_time,
                    moe_dense_ffn_mode=moe_dense_ffn_mode,
                    hide_moe_pe_latency=hide_moe_pe_latency,
                    power_constraint=power_constraint)
    if output_file is not None:
        write_csv(output_file, perfs)


def main():
    parser = argparse.ArgumentParser(
        description="Model configuration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    ## set system configuration
    parser.add_argument(
        "--system",
        type=str,
        default="dgx",
        help="dgx (each GPU has 80GB HBM), \
              dgx-cpu (In dgx, offloading the attention layer to cpu), \
              dgx-attacc (dgx + attacc), \
              h100-ndp (1xH100 + 1xDDR-NDP preset)")
    parser.add_argument(
        "--gpu",
        type=str,
        default='A100a',
        help="GPU type (A100a and H100), A100a is A100 with HBM3")
    parser.add_argument("--ngpu",
                        type=int,
                        default=8,
                        help="number of GPUs in DGX system. default=8")
    parser.add_argument("--gmemcap",
                        type=int,
                        default=80,
                        help="memory capacity per GPU (GB). default=80")



    ## set attacc configuration
    parser.add_argument("--pim",
                        type=str,
                        default='bank',
                        help="pim mode. list: bank, bg, buffer")
    parser.add_argument("--powerlimit",
                        action='store_true',
                        help="power constraint for PIM ")
    parser.add_argument("--ffopt",
                        action='store_true',
                        help="apply feedforward parallel optimization")
    parser.add_argument("--pipeopt",
                        action='store_true',
                        help="apply pipeline optimization ")
    parser.add_argument(
        "--attn_on_ndp",
        action='store_true',
        help="Offload attention matmul/softmax path to NDP (default: attention runs on GPU)")

    ## set model and service environment
    # TODO(model-ext): Add new model names here for CLI discoverability,
    # then add architecture in src/config.py::make_model_config and
    # model-specific MoE behavior in src/model.py::Transformer.__init__.
    parser.add_argument(
        "--model",
        type=str,
        default='GPT-175B',
        help="model list: GPT-175B, LLAMA-65B, MT-530B, OPT-66B")
    parser.add_argument("--word",
                        type=int,
                        default='2',
                        help="word size (precision): 1(INT8), 2(FP16)")
    parser.add_argument("--lin",
                        type=int,
                        default=2048,
                        help="input sequence length")
    parser.add_argument("--lout",
                        type=int,
                        default=128,
                        help="number of generated tokens")
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help=
        "batch size, default = 1"
    )
    # TODO(model-ext): If you want per-model default expert/top-k values from CLI,
    # add model-aware fallback logic after args parsing (before make_model_config).
    parser.add_argument("--moe_experts", type=int, default=8, help="Total number of experts in MoE layer")
    parser.add_argument("--moe_topk", type=int, default=1, help="Only compute top-k experts per token")
    parser.add_argument(
        "--gpu_fc_ratio",
        type=float,
        default=1.0,
        help="Ratio of dense_ffn FC layers assigned to GPU in PIM mode (0.0~1.0)")
    parser.add_argument(
        "--gpu_moe_experts",
        type=int,
        default=-1,
        help="Number of experts pinned on GPU after prefill (-1: auto, PIM systems only)")
    parser.add_argument(
        "--ndp_expert_wbit_budget",
        type=int,
        choices=[2, 3],
        default=None,
        help="Average expert weight bit budget on NDP MOE_FC layers (weight-only quantization)")
    parser.add_argument(
        "--baseline_mode",
        type=str,
        default='cameo',
        choices=['cameo', 'monde', 'hobbit'],
        help="MoE baseline policy to simulate")
    parser.add_argument(
        "--monde_gpu_expert_ratio",
        type=float,
        default=0.06,
        help="MoNDE MD+LB: fraction of activated experts assigned to GPU")
    parser.add_argument(
        "--hobbit_hit_rate",
        type=float,
        default=0.55,
        help="Hobbit GPU expert cache hit rate")
    parser.add_argument(
        "--hobbit_miss_fp16_ratio",
        type=float,
        default=0.67,
        help="Hobbit miss precision mix: FP16 ratio")
    parser.add_argument(
        "--hobbit_miss_int4_ratio",
        type=float,
        default=0.30,
        help="Hobbit miss precision mix: INT4 ratio")
    parser.add_argument(
        "--hobbit_miss_skip_ratio",
        type=float,
        default=0.03,
        help="Hobbit miss precision mix: skip ratio")
    parser.add_argument(
        "--gen_weight_load_time",
        type=str,
        choices=['on', 'off'],
        default='off',
        help="Include GPU weight load time during generation")
    parser.add_argument(
        "--moe_dense_ffn_mode",
        type=str,
        choices=['auto', 'on', 'off'],
        default='auto',
        help="Control extra dense_ffn path in MoE blocks (auto keeps model-specific defaults)")
    parser.add_argument(
        "--hide_moe_pe_latency",
        dest='hide_moe_pe_latency',
        action='store_true',
        help="Hide MoE parameter transfer latency under expert compute latency (g + max(p, e), ignore activation transfer a)")
    parser.add_argument(
        "--no_hide_moe_pe_latency",
        dest='hide_moe_pe_latency',
        action='store_false',
        help="Disable MoE parameter-transfer/compute latency hide")
    parser.set_defaults(hide_moe_pe_latency=True)
    args = parser.parse_args()

    if args.moe_experts <= 0:
        parser.error("--moe_experts must be a positive integer")
    if args.moe_topk <= 0:
        parser.error("--moe_topk must be a positive integer")
    if args.moe_topk > args.moe_experts:
        parser.error("--moe_topk must be <= --moe_experts")
    if args.gpu_fc_ratio < 0.0 or args.gpu_fc_ratio > 1.0:
        parser.error("--gpu_fc_ratio must be in [0.0, 1.0]")
    if args.monde_gpu_expert_ratio < 0.0 or args.monde_gpu_expert_ratio > 1.0:
        parser.error("--monde_gpu_expert_ratio must be in [0.0, 1.0]")
    if args.hobbit_hit_rate < 0.0 or args.hobbit_hit_rate > 1.0:
        parser.error("--hobbit_hit_rate must be in [0.0, 1.0]")
    if args.hobbit_miss_fp16_ratio < 0.0 or args.hobbit_miss_fp16_ratio > 1.0:
        parser.error("--hobbit_miss_fp16_ratio must be in [0.0, 1.0]")
    if args.hobbit_miss_int4_ratio < 0.0 or args.hobbit_miss_int4_ratio > 1.0:
        parser.error("--hobbit_miss_int4_ratio must be in [0.0, 1.0]")
    if args.hobbit_miss_skip_ratio < 0.0 or args.hobbit_miss_skip_ratio > 1.0:
        parser.error("--hobbit_miss_skip_ratio must be in [0.0, 1.0]")
    if args.hobbit_miss_fp16_ratio + args.hobbit_miss_int4_ratio + args.hobbit_miss_skip_ratio <= 0.0:
        parser.error("Hobbit miss precision ratios must sum to > 0")

    global RAMULATOR
    if RAMULATOR:
        print("The Ramulator {}".format(RAMULATOR))

    if args.gpu == 'H100':
        gpu_device = GPUType.H100
    elif args.gpu == 'A100a':
        gpu_device = GPUType.A100a
    else:
        assert 0

    if args.system == 'h100-ndp':
        print("{}: (H100 x 1), PIM:{}, PCIe Gen5 x16, [Lin, Lout, batch]: {}".
              format(args.system, args.pim, [args.lin, args.lout, args.batch]))
    elif args.system == 'dgx-attacc':
        print("{}: ({} x {}), PIM:{}, [Lin, Lout, batch]: {}".format(
            args.system, args.gpu, args.ngpu, args.pim,
            [args.lin, args.lout, args.batch]))
    else:
        print("{}: ({} x {}), [Lin, Lout, batch]: {}".format(
            args.system, args.gpu, args.ngpu,
            [args.lin, args.lout, args.batch]))
    num_gpu = args.ngpu
    gmem_cap = args.gmemcap * 1024 * 1024 * 1024
    if args.system == 'h100-ndp':
        gpu_device = GPUType.H100
        num_gpu = 1
        gmem_cap = 80 * 1024 * 1024 * 1024
    output_path = "output.csv"
    if os.path.exists(output_path):
        os.system("rm " + output_path)

    # set system
    dtype = DataType.W16A16 if args.word == 2 else DataType.W8A8
    modelinfos = make_model_config(args.model, dtype, args.moe_experts, args.moe_topk)
    xpu_config = make_xpu_config(gpu_device, num_gpu=num_gpu, mem_cap=gmem_cap)
    system = System(xpu_config['GPU'], modelinfos)
    if args.system in ['dgx-attacc', 'h100-ndp']:
        if args.pim == "bg":
            pim_type = PIMType.BG
        elif args.pim == "buffer":
            pim_type = PIMType.BUFFER
        else:
            pim_type = PIMType.BA
        interface_type = InterfaceType.NVLINK3
        pim_kwargs = {}
        if args.system == 'h100-ndp':
            interface_type = InterfaceType.PCIE5
            pim_kwargs = {
                'num_attacc': 1,
                'num_hbm': 1,
                'ndp_capacity_gb': 512,
                'ndp_bandwidth_gbps': 512,
                'ndp_compute_units': 64,
                'ndp_array_h': 4,
                'ndp_array_w': 4,
                'ndp_clock_ghz': 1.0
            }
        pim_config = make_pim_config(pim_type,
                                     interface_type,
                                     power_constraint=args.powerlimit,
                                     **pim_kwargs)
        system.set_accelerator(modelinfos, DeviceType.PIM, pim_config)

    elif args.system in ['dgx-cpu']:
        xpu_config = make_xpu_config(gpu_device)
        system.set_xpu(xpu_config['GPU'])
        system.set_accelerator(modelinfos, DeviceType.CPU, xpu_config['CPU'])

    run(system,
        args.batch,
        args.lin,
        args.lout,
        pipe=args.pipeopt,
        parallel=args.ffopt,
        attn_on_ndp=args.attn_on_ndp,
        gpu_fc_ratio=args.gpu_fc_ratio,
        gpu_moe_experts=args.gpu_moe_experts,
        ndp_expert_wbit_budget=args.ndp_expert_wbit_budget,
        baseline_mode=args.baseline_mode,
        monde_gpu_expert_ratio=args.monde_gpu_expert_ratio,
        hobbit_hit_rate=args.hobbit_hit_rate,
        hobbit_miss_fp16_ratio=args.hobbit_miss_fp16_ratio,
        hobbit_miss_int4_ratio=args.hobbit_miss_int4_ratio,
        hobbit_miss_skip_ratio=args.hobbit_miss_skip_ratio,
        gen_weight_load_time=(args.gen_weight_load_time == 'on'),
        moe_dense_ffn_mode=args.moe_dense_ffn_mode,
        hide_moe_pe_latency=args.hide_moe_pe_latency,
        output_file=output_path,
        power_constraint=args.powerlimit)


if __name__ == "__main__":
    main()
