import AnidhaLogo from "@/assets/AnidhaLogo";

export default function LandingFooter() {
  return (
    <footer className="border-t border-navy-800 bg-navy-950 px-6 py-10">
      <div className="mx-auto max-w-7xl">
        <div className="flex flex-col items-center justify-between gap-6 sm:flex-row">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <AnidhaLogo size={32} />
            <div>
              <p className="text-sm font-bold text-white">VaidyaNetra</p>
              <p className="text-[11px] text-navy-400">
                Powered by Anidha Tech Solutions
              </p>
            </div>
          </div>

          {/* Links */}
          <div className="flex items-center gap-6 text-sm text-navy-400">
            <a href="#" className="transition-colors hover:text-white">
              About
            </a>
            <a href="#" className="transition-colors hover:text-white">
              Contact
            </a>
            <a href="#" className="transition-colors hover:text-white">
              Documentation
            </a>
            <a href="#" className="transition-colors hover:text-white">
              Privacy Policy
            </a>
          </div>
        </div>

        <div className="mt-8 border-t border-navy-800 pt-6 text-center">
          <p className="text-xs text-navy-500">
            &copy; {new Date().getFullYear()} Anidha Tech Solutions Pvt. Ltd.
            All rights reserved. — For authorized CDSCO personnel only.
          </p>
        </div>
      </div>
    </footer>
  );
}
