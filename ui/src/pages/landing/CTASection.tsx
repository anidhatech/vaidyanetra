import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import Button from "@/components/ui/Button";

export default function CTASection() {
  return (
    <section className="bg-navy-950 py-20">
      <div className="mx-auto max-w-3xl px-6 text-center">
        <h2 className="text-3xl font-bold text-white">
          Transform Regulatory Review with AI
        </h2>
        <p className="mx-auto mt-4 max-w-xl text-sm leading-relaxed text-navy-300">
          Accelerate CDSCO submission reviews, reduce manual effort, and
          improve compliance accuracy with VaidyaNetra's end-to-end
          automation platform.
        </p>
        <div className="mt-8 flex flex-wrap items-center justify-center gap-4">
          <Link to="/">
            <button className="inline-flex items-center gap-2 rounded-lg bg-white px-6 py-3 text-sm font-semibold text-navy-900 transition-colors hover:bg-navy-100">
              Login to Dashboard
              <ArrowRight className="h-4 w-4" />
            </button>
          </Link>
          <a href="#workflow">
            <button className="inline-flex items-center gap-2 rounded-lg border border-navy-600 px-6 py-3 text-sm font-semibold text-navy-200 transition-colors hover:border-navy-400 hover:text-white">
              Learn More
            </button>
          </a>
        </div>
      </div>
    </section>
  );
}
