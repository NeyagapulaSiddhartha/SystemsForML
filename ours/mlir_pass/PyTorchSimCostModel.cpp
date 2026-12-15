//===- PyTorchSimCostModel.cpp --------------------------------------------===//
//
// Compile-time cost-model analysis pass for PyTorchSim.
//
// Runs in the same pipeline position as -test-tile-operation-graph, i.e. AFTER
// -test-loop-padding, -dma-fine-grained, -global-idx and -test-pytorchsim-to-vcix,
// so it observes the instruction stream TOGSim will actually execute.
//
// Emits per-kernel structural counts as JSON.  It reads NOTHING from gem5 or the
// simulator: only loop bounds, memref shapes and DMA attributes.
//
//   mlir-opt --load-pass-plugin=libPyTorchSimCostModel.so \
//            <...pipeline...> -pytorchsim-cost-model='out=cost.json' k.mlir
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>
#include <vector>
#include <map>

using namespace mlir;

namespace {

/// Matmul geometry collected before -test-pytorchsim-to-vcix erases linalg.matmul.
/// The plugin is loaded once per mlir-opt run, so a file-scope store carries it
/// from the stage-1 invocation to the stage-2 one in the same pipeline.
struct MatmulShape { int64_t M, K, N, elem, batch, reps; };
static std::vector<MatmulShape> g_matmuls;

/// Trip count of an affine.for with constant bounds; 1 if not statically known.
static int64_t tripCount(affine::AffineForOp f) {
  if (!f.hasConstantLowerBound() || !f.hasConstantUpperBound())
    return 1;
  int64_t lo = f.getConstantLowerBound(), hi = f.getConstantUpperBound();
  int64_t st = f.getStepAsInt();
  if (st <= 0) return 1;
  int64_t n = (hi - lo + st - 1) / st;
  return n > 0 ? n : 1;
}

static bool hasFlag(Operation *op, StringRef name) {
  if (auto a = op->getAttrOfType<BoolAttr>(name)) return a.getValue();
  if (auto a = op->getAttrOfType<UnitAttr>(name)) return true;
  return false;
}

/// Product of enclosing affine.for trip counts.  `skipOuter` drops the
/// outer_loop levels, which define the subgraph split (one subgraph per core)
/// rather than work repeated inside a core.
static int64_t repetition(Operation *op, bool skipOuter = true) {
  int64_t r = 1;
  for (auto f = op->getParentOfType<affine::AffineForOp>(); f;
       f = f->getParentOfType<affine::AffineForOp>()) {
    if (skipOuter && hasFlag(f, "outer_loop")) continue;
    r *= tripCount(f);
  }
  return r;
}

static std::vector<int64_t> intArray(Operation *op, StringRef name) {
  std::vector<int64_t> v;
  if (auto arr = op->getAttrOfType<ArrayAttr>(name))
    for (Attribute a : arr)
      if (auto i = dyn_cast<IntegerAttr>(a)) v.push_back(i.getInt());
  return v;
}

/// Element size in bytes of the scratchpad-side (memory space 1) operand.
static int64_t elemBytes(Operation *op) {
  for (Value v : op->getOperands())
    if (auto mt = dyn_cast<MemRefType>(v.getType()))
      if (mt.getElementType().isIntOrFloat())
        return mt.getElementTypeBitWidth() / 8;
  return 4;
}

/// The scratchpad memref (memory space 1) touched by this DMA, if any.
static MemRefType spadType(Operation *op) {
  for (Value v : op->getOperands())
    if (auto mt = dyn_cast<MemRefType>(v.getType())) {
      if (auto sp = dyn_cast_or_null<IntegerAttr>(mt.getMemorySpace()))
        if (sp.getInt() == 1) return mt;
    }
  return nullptr;
}

/// Async DMA tag de-duplication (TOGSim Core.cc:227): an async DMA whose tag key already
/// exists in the subgraph is skipped entirely -- no issue, no data moved.  The key is built
/// from the tag index expression, so an enclosing loop whose induction variable does NOT
/// feed that expression produces a repeated key and only its first iteration transfers.
static void collectIVs(Value v, llvm::SmallPtrSetImpl<Operation *> &seenOps,
                       llvm::SmallPtrSetImpl<void *> &ivs, int depth = 0) {
  if (depth > 8 || !v) return;
  if (auto ba = dyn_cast<BlockArgument>(v)) { ivs.insert(ba.getAsOpaquePointer()); return; }
  Operation *def = v.getDefiningOp();
  if (!def || !seenOps.insert(def).second) return;
  for (Value o : def->getOperands()) collectIVs(o, seenOps, ivs, depth + 1);
}

/// Trip-count product of enclosing loops whose IV feeds `tagIdx` (accumulation loops always
/// contribute: their index is a separate component of the key).
static int64_t dedupReps(Operation *op, Value tagIdx) {
  llvm::SmallPtrSet<Operation *, 16> seen;
  llvm::SmallPtrSet<void *, 8> ivs;
  collectIVs(tagIdx, seen, ivs);
  int64_t p = 1;
  for (auto f = op->getParentOfType<affine::AffineForOp>(); f;
       f = f->getParentOfType<affine::AffineForOp>()) {
    if (hasFlag(f, "outer_loop")) continue;
    bool inKey = ivs.count(f.getInductionVar().getAsOpaquePointer()) ||
                 hasFlag(f, "accumulation_loop");
    if (inKey) p *= tripCount(f);
  }
  return p;
}

/// The tag operand of a memref.dma_start is the rank-1 i32 memref; its index follows it.
static Value tagIndexOf(Operation *op) {
  auto ops = op->getOperands();
  for (size_t i = 0; i < ops.size(); ++i) {
    auto mt = dyn_cast<MemRefType>(ops[i].getType());
    if (mt && mt.getRank() == 1 && mt.getElementType().isInteger(32) && i + 1 < ops.size())
      return ops[i + 1];
  }
  return Value();
}

struct DmaInfo {
  int64_t bytes = 0, subtile = 0, movin = 0, reps = 0, rawReps = 0, run = 0;
  bool isStore = false, isAsync = false;
  /// Identity and total size of the DRAM-side buffer.  Two DMAs sharing `src` touch the
  /// same tensor, so the second pass over it is served by L2 and never reaches DRAM.
  std::string src = "?";
  int64_t foot = 0;
};

/// The DRAM-side (memory space 0) memref operand of a dma_start, with a stable name.
static std::pair<std::string, int64_t> dramBuffer(Operation *op) {
  for (Value v : op->getOperands()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt) continue;
    auto sp = dyn_cast_or_null<IntegerAttr>(mt.getMemorySpace());
    if (sp && sp.getInt() == 1) continue;          // scratchpad side
    int64_t n = 1;
    for (int64_t d : mt.getShape()) n *= d;
    n *= std::max<int64_t>(1, mt.getElementType().getIntOrFloatBitWidth() / 8);
    std::string nm;
    if (auto ba = dyn_cast<BlockArgument>(v)) nm = "arg" + std::to_string(ba.getArgNumber());
    else if (Operation *d = v.getDefiningOp()) {
      llvm::raw_string_ostream os(nm);
      os << d->getName().getStringRef() << "@" << (const void *)d;
    }
    return {nm.empty() ? "?" : nm, n};
  }
  return {"?", 0};
}

struct CostModelPass
    : public PassWrapper<CostModelPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CostModelPass)

  CostModelPass() = default;
  CostModelPass(const CostModelPass &o) : PassWrapper(o) {}

  Option<std::string> outFile{*this, "out",
      llvm::cl::desc("write the cost terms as JSON to this file"),
      llvm::cl::init("")};
  Option<int> l0aBytes{*this, "l0a",
      llvm::cl::desc("L0A size in bytes (decides X residency across the N sweep)"),
      llvm::cl::init(65536)};
  Option<int> arrayDim{*this, "array",
      llvm::cl::desc("systolic array dimension (vpu_num_lanes)"),
      llvm::cl::init(16)};
  Option<int> stage{*this, "stage",
      llvm::cl::desc("1 = collect linalg.matmul geometry (run before pytorchsim-to-vcix); "
                     "2 = emit the full cost JSON (run after it)"),
      llvm::cl::init(2)};
  Option<int> vlenBits{*this, "vlen",
      llvm::cl::desc("vector register width in bits"), llvm::cl::init(256)};

  StringRef getArgument() const final { return "pytorchsim-cost-model"; }
  StringRef getDescription() const final {
    return "Structural compile-time cost terms for the PyTorchSim DVFS model";
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    if (stage == 1) {                       // collect geometry, emit nothing
      g_matmuls.clear();
      for (auto func : mod.getOps<func::FuncOp>()) {
        if (func.getName() != "kernel") continue;
        func.walk([&](Operation *op) {
          if (op->getName().getStringRef() != "linalg.matmul") return;
          SmallVector<MemRefType,2> mrs;
          for (Value v : op->getOperands())
            if (auto mt = dyn_cast<MemRefType>(v.getType())) mrs.push_back(mt);
          if (mrs.size() < 2) return;
          auto A = mrs[0].getShape(), B = mrs[1].getShape();
          if (A.size() < 2 || B.size() < 2) return;
          int64_t e = mrs[0].getElementTypeBitWidth() / 8;
          int64_t batch = 1;
          for (size_t i = 0; i + 2 < A.size(); ++i) batch *= A[i];
          g_matmuls.push_back({A[A.size()-2], A[A.size()-1], B[B.size()-1],
                               e, batch, repetition(op)});
        });
      }
      markAllAnalysesPreserved();
      return;
    }

    int64_t subgraphs = 1;
    int64_t nMatmul = 0, nPreload = 0, nVector = 0, nBar = 0;
    int64_t nPreloadPush = 0, vecBytes = 0;
    int64_t nMovin = 0, nMovout = 0;
    int64_t dmaBytesIn = 0, dmaBytesOut = 0;
    std::vector<DmaInfo> dmas;
    std::map<std::string,int64_t> vcixHisto;

    for (auto func : mod.getOps<func::FuncOp>()) {
      if (func.getName() != "kernel") continue;

      // subgraph count = product of the outer_loop trip counts
      func.walk([&](affine::AffineForOp f) {
        if (hasFlag(f, "outer_loop")) subgraphs *= tripCount(f);
      });

      func.walk([&](Operation *op) {
        StringRef name = op->getName().getStringRef();
        int64_t reps = repetition(op);

        if (name == "memref.dma_start") {
          DmaInfo d;
          d.isAsync = hasFlag(op, "async");
          Value tagIdx = tagIndexOf(op);
          d.reps = (d.isAsync && tagIdx) ? dedupReps(op, tagIdx) : reps;
          d.rawReps = reps;
          int64_t e = elemBytes(op);

          // AFTER -dma-fine-grained each memref.dma_start instance IS one MOVIN:
          // the pass has already wrapped the transfer in inner_loop loops whose trip
          // count is the split, so `reps` carries it.  Multiplying by
          // bytes/subtile as well double-counts (seen as exactly 16x on kernels
          // whose fine-grained loops have trip count 16).
          auto sub = intArray(op, "subtile_size");
          int64_t sb = e;
          for (int64_t s : sub) sb *= s;
          if (!sub.empty()) {
            d.bytes = sb;                       // this granule
          } else if (MemRefType mt = spadType(op)) {
            int64_t n = 1;
            for (int64_t s : mt.getShape()) n *= s;
            d.bytes = n * e;
          }
          d.subtile = d.bytes;
          d.movin = 1;

          // Contiguous DRAM run = extent of whichever dim carries unit stride.
          // NOT necessarily the innermost one.
          auto ds = intArray(op, "dram_stride");
          // Contiguous DRAM run = extent of whichever dim carries unit stride.  When the
          // transfer has no subtile_size the shape comes from the scratchpad memref --
          // falling back to one element collapses the effective bandwidth (7x error on
          // the elementwise kernels).
          std::vector<int64_t> dims = sub;
          if (dims.empty())
            if (MemRefType mt = spadType(op))
              for (int64_t x : mt.getShape()) dims.push_back(x);
          d.run = e;
          if (!ds.empty() && ds.size() == dims.size())
            for (size_t i = 0; i < ds.size(); ++i)
              if (ds[i] == 1) d.run = std::max(d.run, dims[i] * e);

          { auto db = dramBuffer(op); d.src = db.first; d.foot = db.second; }

          // direction: operand 0 in memory space 1 => store
          Value first = op->getOperand(0);
          if (auto mt = dyn_cast<MemRefType>(first.getType()))
            if (auto sp = dyn_cast_or_null<IntegerAttr>(mt.getMemorySpace()))
              d.isStore = (sp.getInt() == 1);

          (d.isStore ? nMovout : nMovin) += d.reps;
          (d.isStore ? dmaBytesOut : dmaBytesIn) += d.bytes * d.reps;
          dmas.push_back(d);
        } else if (name == "memref.dma_wait") {
          nBar += reps;                       // becomes Opcode::BAR in TOGSim
        } else if (name.starts_with("vcix.")) {
          { int64_t oc=-1, im=-1;
            if (auto a = op->getAttrOfType<IntegerAttr>("opcode")) oc=a.getInt();
            if (auto a = op->getAttrOfType<IntegerAttr>("imm"))    im=a.getInt();
            std::string k = (name + " opcode=" + std::to_string(oc) +
                             " imm=" + std::to_string(im)).str();
            vcixHisto[k] += reps; }
          // -test-pytorchsim-to-vcix lowers the systolic ops to vcix intrinsics;
          // opcode 1 = weight preload, opcode 0 = matmul issue.
          // -test-pytorchsim-to-vcix lowers each systolic instruction to:
          //   PRELOAD : `vregs` x vcix.iv(opcode=1)          (operand push only)
          //   MATMUL  : `vregs` x vcix.iv(opcode=0), then one vcix.i(opcode=1,imm=4)
          //             trigger, then vcix.v.i(opcode=2) result reads
          // where vregs = arrayDim * 32 bits / vlen  (a 16-wide row spans `vregs`
          // vector registers).  Count the trigger for matmuls and divide the
          // operand pushes for preloads.
          auto oc = op->getAttrOfType<IntegerAttr>("opcode");
          if (oc) {
            if (name == "vcix.i" && oc.getInt() == 1) nMatmul += reps;
            else if (name == "vcix.iv" && oc.getInt() == 1) nPreloadPush += reps;
          }
        } else if (name.starts_with("vector.") || name.starts_with("arith.") ||
                   name.starts_with("math.")) {
          // Vector-unit work.  In a systolic kernel these ops only marshal
          // operands into the vcix intrinsics, so they are discounted below.
          for (Value r : op->getResults())
            if (auto vt = dyn_cast<VectorType>(r.getType())) {
              nVector += reps;
              vecBytes += reps * vt.getNumElements() *
                          (vt.getElementTypeBitWidth() / 8);
              break;
            }
        }
      });
    }

    // a 16-wide systolic row spans this many vector registers
    int64_t vregs = std::max<int64_t>(1, (int64_t)arrayDim * 32 / vlenBits);
    nPreload = nPreloadPush / vregs;
    if (nMatmul > 0 || nPreload > 0) { nVector = 0; vecBytes = 0; }

    // geometry from stage 1: systolic rows and L0 (MTE1) operand bytes
    int64_t sa_rows = 0, mte1_bytes = 0, mm_from_shape = 0, pre_from_shape = 0;
    for (const MatmulShape &m : g_matmuls) {
      int64_t A = arrayDim;
      int64_t mb = (m.M + A - 1)/A, kb = (m.K + A - 1)/A, nb = (m.N + A - 1)/A;
      int64_t blk = A*A*m.elem;
      int64_t mm = mb*kb*nb*m.batch*m.reps, pre = kb*nb*m.batch*m.reps;
      mm_from_shape += mm; pre_from_shape += pre;
      sa_rows += m.M*kb*nb*m.batch*m.reps;
      bool xFits = m.M*m.K*m.elem <= (int64_t)l0aBytes/2;
      mte1_bytes += pre*blk + (xFits ? mb*kb*m.batch*m.reps*blk : mm*blk);
    }

    std::string json;
    llvm::raw_string_ostream os(json);
    os << "{\n";
    os << "  \"subgraphs\": "  << subgraphs  << ",\n";
    os << "  \"n_matmul\": "   << nMatmul    << ",\n";
    os << "  \"n_preload\": "  << nPreload   << ",\n";
    os << "  \"n_vector\": "   << nVector    << ",\n";
    os << "  \"sa_rows\": "    << sa_rows    << ",\n";
    os << "  \"mte1_bytes\": " << mte1_bytes << ",\n";
    os << "  \"n_matmul_shape\": "  << mm_from_shape  << ",\n";
    os << "  \"n_preload_shape\": " << pre_from_shape << ",\n";
    os << "  \"vec_bytes\": "  << vecBytes   << ",\n";
    os << "  \"n_bar\": "      << nBar       << ",\n";
    os << "  \"n_movin\": "    << nMovin     << ",\n";
    os << "  \"n_movout\": "   << nMovout    << ",\n";
    os << "  \"dma_bytes_in\": "  << dmaBytesIn  << ",\n";
    os << "  \"dma_bytes_out\": " << dmaBytesOut << ",\n";
    os << "  \"dmas\": [\n";
    for (size_t i = 0; i < dmas.size(); ++i) {
      const DmaInfo &d = dmas[i];
      os << "    {\"bytes\": " << d.bytes << ", \"subtile\": " << d.subtile
         << ", \"movin\": " << d.movin << ", \"reps\": " << d.reps
         << ", \"run\": " << d.run
         << ", \"store\": " << (d.isStore ? "true" : "false")
         << ", \"async\": " << (d.isAsync ? "true" : "false")
         << ", \"src\": \"" << d.src << "\", \"foot\": " << d.foot << "}"
         << (i + 1 < dmas.size() ? "," : "") << "\n";
    }
    os << "  ],\n  \"vcix_histogram\": {\n";
    { size_t i=0; for (auto &kv : vcixHisto) {
        os << "    \"" << kv.first << "\": " << kv.second
           << (++i < vcixHisto.size() ? "," : "") << "\n"; } }
    os << "  }\n}\n";

    if (outFile.empty()) {
      llvm::errs() << json;
    } else {
      std::error_code ec;
      llvm::raw_fd_ostream f(outFile, ec, llvm::sys::fs::OF_Text);
      if (ec) { llvm::errs() << "cost-model: cannot write " << outFile << "\n"; }
      else f << json;
    }
    markAllAnalysesPreserved();          // pure analysis: the IR is untouched
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::mlir::PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "PyTorchSimCostModel", LLVM_VERSION_STRING,
          []() { PassRegistration<CostModelPass>(); }};
}
