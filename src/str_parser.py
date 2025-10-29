import functools
import re
import traceback

from pint import UnitRegistry
from quantulum3 import parser

from src.num_prop_data import cached_property


class QuantityParser:
    @cached_property
    def number_pattern(self):
        return re.compile("-?[0-9,.]+")

    @property
    def default_value(self):
        return 0

    @cached_property
    def parse_with_parser(self):
        ureg = UnitRegistry()

        def parse(
            text,
            default_on_error=False,
            error_sentinel=None,
        ):
            text = text.split("\\n")[0]
            text = text.strip(".")

            try:
                quantity = ureg.Quantity(text)
            except Exception:
                try:
                    # "unit" BC (before Christ) causes an exception in
                    # quantulum. Workaround: turn the string into a negative
                    # year
                    if text.lower().endswith("bc"):
                        text = "-" + text[:-2]
                    quantities = parser.parse(text)
                except Exception:
                    traceback.print_exc()
                    quantities = None
                if not quantities:
                    return error_sentinel
                quantity = quantities[0]
                if quantity.unit.name == "dimensionless":
                    quantity_str = str(quantity.value)
                else:
                    quantity_str = f"{quantity.value} {quantity.unit.name}"
                try:
                    quantity = ureg.Quantity(quantity_str)
                except Exception:
                    if default_on_error:
                        return self.default_value
                    else:
                        return error_sentinel

            # MEMO: ARMで`model = mip_Model()`がエラーになるのでコメントアウト
            # # convert time values to years
            # if "[time]" in set((quantity.dimensionality.keys())):
            #     quantity = quantity.to_preferred([ureg.Unit("year")])

            magnitude = quantity.m
            return magnitude

        return parse

    @functools.cache
    def __call__(
        self,
        text,
        default_on_error=False,
        error_sentinel=None,
    ):
        value = self.parse_with_parser(
            text,
            default_on_error=False,
            error_sentinel=error_sentinel,
        )
        if value is not error_sentinel:
            return value
        return self.parse_with_regex(
            text,
            default_on_error=default_on_error,
            error_sentinel=error_sentinel,
        )

    def parse_with_regex(self, text, default_on_error=False, error_sentinel=None):
        match = self.number_pattern.search(text.strip())
        if match:
            num_str = match.group().lstrip(",.").rstrip(",")
        else:
            num_str = ""
        try:
            return float(num_str)
        except ValueError:
            if default_on_error:
                return self.default_value
            else:
                return error_sentinel

    def parse_with_default(self, text):
        return self(text, default_on_error=True)

    def preds_error_mask(self, raw_preds):
        sentinel = object()
        return [
            self.parse_with_parser(pred, error_sentinel=sentinel) == sentinel
            for pred in raw_preds
        ]
