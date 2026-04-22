import AnidhaLogo from "@/assets/AnidhaLogo";

export default function Footer() {
  return (
    <footer className="border-t border-border-subtle bg-white px-6 py-4">
      <div className="flex flex-col items-center justify-between gap-2 sm:flex-row">
        <div className="flex items-center gap-2">
          <AnidhaLogo size={20} />
          <span className="text-xs text-navy-400">
            Powered by{" "}
            <span className="font-semibold text-navy-600">
              Anidha Tech Solutions
            </span>
          </span>
        </div>
        <p className="text-xs text-navy-400">
          &copy; {new Date().getFullYear()} Anidha Tech Solutions Pvt. Ltd. All
          rights reserved.
        </p>
      </div>
    </footer>
  );
}
