import { Link } from "react-router-dom";
import AnidhaLogo from "@/assets/AnidhaLogo";
import Button from "@/components/ui/Button";

export default function LandingNavbar() {
  return (
    <header className="sticky top-0 z-40 border-b border-border-subtle bg-white/90 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
        {/* Brand */}
        <Link to="/landing" className="flex items-center gap-3">
          <AnidhaLogo size={36} />
          <div>
            <span className="text-base font-bold tracking-wide text-navy-900">
              VaidyaNetra
            </span>
            <p className="text-[10px] font-medium tracking-wider text-navy-400 uppercase leading-none">
              Anidha Tech Solutions
            </p>
          </div>
        </Link>

        {/* Right nav */}
        <nav className="flex items-center gap-6">
          <a
            href="#features"
            className="hidden text-sm font-medium text-navy-600 transition-colors hover:text-navy-900 md:block"
          >
            Features
          </a>
          <a
            href="#workflow"
            className="hidden text-sm font-medium text-navy-600 transition-colors hover:text-navy-900 md:block"
          >
            Workflow
          </a>
          <a
            href="#integrations"
            className="hidden text-sm font-medium text-navy-600 transition-colors hover:text-navy-900 md:block"
          >
            Integrations
          </a>
          <Link to="/">
            <Button size="md">Login to Dashboard</Button>
          </Link>
        </nav>
      </div>
    </header>
  );
}
