"""Behavioral checks that do not require or tune against the trained test set."""
import torch

from shared import WORD_DIM,DecisionModel,context_ids,SEP_IDX
from predict_context import Corrector


def main():
    torch.set_num_threads(2)
    first=torch.tensor([context_ids("코드에서 go 함수를 호출해",5,7)])
    second=torch.tensor([context_ids("그 일은 내가 go 줄게",8,10)])
    assert first.shape==second.shape and (first==SEP_IDX).sum()==1
    words=torch.randn(1,WORD_DIM)
    token=DecisionModel(False).eval()
    assert torch.equal(token(words,first),token(words,second))
    ctx=DecisionModel(True).eval()
    a,b=ctx(words,first),ctx(words,second)
    assert not torch.allclose(a,b)
    torch.nn.functional.cross_entropy(ctx(words,first),torch.tensor([1])).backward()
    assert ctx.embedding.weight.grad.abs().sum()>0
    assert ctx.embedding.weight.grad[0].abs().sum()==0

    class Frozen:
        def prepare(self,tokens):pass
        def get(self,token):return torch.zeros(WORD_DIM)

    class Constant:
        def __init__(self,convert):self.convert=convert
        def __call__(self,words,contexts):
            logits=torch.zeros(len(words),2);logits[:,int(self.convert)]=20
            return logits

    obj=Corrector.__new__(Corrector);obj.frozen=Frozen();obj.threshold=.9
    obj.model=Constant(True)
    assert obj.correct("오늘  dkssud\t하세요")[0]=="오늘  안녕\t하세요"
    assert obj.correct("dkssud dkssud")[0]=="안녕 안녕"
    assert obj.correct("https://example.com/hello hello@example.com `hello` file.py")[0]=="https://example.com/hello hello@example.com `hello` file.py"
    assert obj.correct("안녕하세요")[0]=="안녕하세요"
    obj.model=Constant(False)
    assert obj.correct("hello Python go")[0]=="hello Python go"
    print("PASS: token-only independence, context sensitivity/gradients, padding, offsets, whitespace, protected spans, and preservation")


if __name__=="__main__":main()
