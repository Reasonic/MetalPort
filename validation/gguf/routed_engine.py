"""Opt-in retrieval before a draft call. The target still verifies every proposal."""
from metalport.gguf.engine import Engine


class RoutedEngine(Engine):
    def __init__(self,*args, minimum=8, fallback_depth=3, consensus=False, **kwargs):
        if not (type(minimum) is int and 3<=minimum<=32 and type(fallback_depth) is int
                and 1<=fallback_depth<=7 and type(consensus) is bool):
            raise ValueError("Invalid proposal route")
        self.route = dict(minimum=minimum, fallback_depth=fallback_depth, consensus=consensus)
        super().__init__(*args,**kwargs)

    def _request(self,*args,**kwargs):
        req=super()._request(*args,**kwargs)
        if req["predictor"] in ("lookup","mtp"):
            req["proposal_route"]=self.route
        return req

    def generate_ids(self,*args,**kwargs):
        row=super().generate_ids(*args,**kwargs)
        if row["stats"]["predictor"] in ("lookup","mtp") and "proposal_route" not in row["stats"]:
            raise ValueError("Rebuild the worker for proposal routing")
        return row
