import { Outlet } from "react-router-dom";
import Sidebar from "./Sidebar";
import Footer from "@/components/common/Footer";

export default function Layout() {
  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <div className="ml-60 flex flex-1 flex-col">
        <main className="flex-1">
          <Outlet />
        </main>
        <Footer />
      </div>
    </div>
  );
}
