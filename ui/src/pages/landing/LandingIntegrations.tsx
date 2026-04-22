import IntegrationEcosystem from "@/components/common/IntegrationEcosystem";

export default function LandingIntegrations() {
  return (
    <section id="integrations" className="bg-white py-20">
      <div className="mx-auto max-w-7xl px-6">
        <div className="mb-10 text-center">
          <p className="text-xs font-semibold text-gov-blue uppercase tracking-widest">
            Ecosystem
          </p>
          <h2 className="mt-2 text-3xl font-bold text-navy-900">
            Designed for Integration with Regulatory &amp; Healthcare Ecosystems
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm text-navy-500">
            Compatible with Indian regulatory portals, global healthcare
            interoperability standards, and enterprise cloud infrastructure.
          </p>
        </div>

        <div className="mx-auto max-w-5xl">
          <IntegrationEcosystem showHeader={false} />
        </div>
      </div>
    </section>
  );
}
